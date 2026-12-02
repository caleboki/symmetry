"""Chat transport and persistent, project scoped free tier accounting."""
import json
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODEL = "gemini-3.8-flash"


class InfrastructureError(Exception):
    """Retry the interrupted request or session."""


@dataclass
class ChatReply:
    message: dict
    usage: dict
    model: str | None
    finish_reason: str | None
    reasoning_effort: str | None = None

    def __iter__(self):
        # Preserve the existing message, usage, model unpacking interface.
        yield self.message
        yield self.usage
        yield self.model


def reported_effort(*objects):
    """Read explicit response metadata. A reasoning token count does not identify a level."""
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        for key in ("reasoning_effort", "thinking_level", "thinkingLevel"):
            if isinstance(obj.get(key), str):
                return obj[key]
        reasoning = obj.get("reasoning")
        if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
            return reasoning["effort"]
        for key in ("extra_content", "google", "thinking_config", "thinkingConfig"):
            if key in obj:
                effort = reported_effort(obj[key])
                if effort is not None:
                    return effort
    return None


def generated_tokens(usage):
    """Include nonprompt tokens even when the adapter reports visible completions alone."""
    completion = usage["completion_tokens"]
    if "total_tokens" in usage and "prompt_tokens" in usage:
        return max(completion, usage["total_tokens"] - usage["prompt_tokens"])
    return completion


class QuotaPause(InfrastructureError):
    def __init__(self, resume_at):
        self.resume_at = resume_at
        super().__init__(f"Quota exhausted until {resume_at}")


@dataclass(frozen=True)
class Limits:
    rpm: int
    tpm: int
    rpd: int

    def __post_init__(self):
        if min(self.rpm, self.tpm, self.rpd) < 1:
            raise ValueError("Free project quotas must be positive")


class Quota:
    """Use one ledger per project and model across processes and run tags."""
    def __init__(self, path, limits):
        self.path, self.limits = Path(path), limits
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS attempts (at REAL, tokens INTEGER)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def reserve(self, tokens, now):
        if tokens > self.limits.tpm:
            raise InfrastructureError("Request exceeds configured minute token capacity")
        local = datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles"))
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            daily, = db.execute("SELECT count(*) FROM attempts WHERE at >= ?",
                                (midnight.timestamp(),)).fetchone()
            if daily >= self.limits.rpd:
                raise QuotaPause((midnight + timedelta(days=1)).timestamp())
            rows = db.execute("SELECT at,tokens FROM attempts WHERE at > ? ORDER BY at",
                              (now - 60,)).fetchall()
            if len(rows) >= self.limits.rpm or tokens + sum(n for _, n in rows) > self.limits.tpm:
                return rows[0][0] + 60 - now
            db.execute("INSERT INTO attempts VALUES (?,?)", (now, tokens))
        return 0


class ChatProvider:
    def __init__(self, base_url, model, key=None, quota=None, client=None):
        self.base_url, self.model = base_url.rstrip("/"), model
        self.key, self.quota = key, quota
        self.client = client or httpx.Client(timeout=90)

    @classmethod
    def gemini_free(cls, ledger, limits):
        return cls(GEMINI_URL, GEMINI_MODEL, os.environ["GEMINI_API_KEY"], Quota(ledger, limits))

    def complete(self, messages, tools, decoding, audit):
        payload = dict(model=self.model, messages=messages, tools=tools, **decoding)
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for attempt in range(4):
            if self.quota:
                # Conservative byte count for input tokens, including function definitions.
                estimate = len(json.dumps(payload, ensure_ascii=False).encode())
                while delay := self.quota.reserve(estimate, time.time()):
                    time.sleep(delay)
            audit("request", payload)
            try:
                response = self.client.post(self.base_url + "/chat/completions",
                                            headers=headers, json=payload)
            except httpx.TransportError as exc:
                audit("transport_error", {"type": type(exc).__name__})
                delay = 2 ** attempt
            else:
                audit("http_response", {"status": response.status_code, "body": response.text})
                if response.is_success:
                    try:
                        data = response.json()
                        if self.base_url == GEMINI_URL.rstrip("/"):
                            usage = data.get("usage", {})
                            if not all(type(usage.get(k)) is int and usage[k] >= 0
                                       for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
                                raise InfrastructureError("Incomplete Gemini usage fields")
                        choice = data["choices"][0]
                        message = choice["message"]
                        usage = data.get("usage", {})
                        return ChatReply(message, usage, data.get("model"), choice.get("finish_reason"),
                                         reported_effort(choice, message, data, usage))
                    except (KeyError, IndexError, TypeError, ValueError) as exc:
                        raise InfrastructureError("Malformed provider envelope") from exc
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise InfrastructureError(f"Provider HTTP {response.status_code}")
                try:
                    delay = float(response.headers.get("Retry-After", 2 ** attempt))
                except ValueError:
                    delay = 2 ** attempt
                if math.isfinite(delay) and delay > 60:
                    raise QuotaPause(time.time() + delay)
            if attempt < 3:
                time.sleep(max(0, delay))
        raise InfrastructureError("Provider retries exhausted")
