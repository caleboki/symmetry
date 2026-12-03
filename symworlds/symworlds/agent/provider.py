"""Chat transport and persistent, project scoped free tier accounting."""
import json
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class InfrastructureError(Exception):
    """Retry the interrupted request or session."""


class DeadlineReached(InfrastructureError):
    """Stop at a resumable boundary when the caller's wall clock deadline arrives."""


def timestamp(when):
    return datetime.fromtimestamp(when, timezone.utc).isoformat(timespec="seconds")


def check_deadline(deadline):
    if deadline is not None and time.time() >= deadline:
        raise DeadlineReached(f"Deadline reached at {timestamp(deadline)}")


def wait_until(wake_at, reason, deadline=None, audit=None):
    now = time.time()
    check_deadline(deadline)
    until = wake_at if deadline is None else min(wake_at, deadline)
    seconds = max(0., until - now)
    print(f"[{timestamp(now)}] Wait {seconds:.0f}s until {timestamp(until)}: {reason}", flush=True)
    if audit:
        audit("retry_wait", dict(at=now, until=until, seconds=seconds, reason=reason))
    time.sleep(seconds)
    check_deadline(deadline)
    print(f"[{timestamp(time.time())}] Resume: {reason}", flush=True)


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


class ContextLimit(Exception):
    def __init__(self, estimated_tokens, tpm):
        self.estimated_tokens, self.tpm = estimated_tokens, tpm
        super().__init__(f"Estimated prompt of {estimated_tokens} tokens exceeds {tpm} TPM")


@dataclass(frozen=True)
class PromptUsage:
    tokens: int | None
    message_count: int
    tools: list


def estimate_prompt_tokens(messages, tools, previous=None):
    tokens = 0
    if previous is not None and previous.tokens is not None:
        tokens = previous.tokens
        messages = messages[previous.message_count:]
        tools = [tool for tool in tools if tool not in previous.tools]
    # Numeric observations are token dense. All five Gemma calibration sessions
    # used at least 1.55 serialized bytes per additional reported prompt token.
    size = sum(len(json.dumps(item, ensure_ascii=False).encode()) for item in (*messages, *tools))
    return tokens + math.ceil(size / 1.5)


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
            # Leave the attempts schema compatible with existing runners and ledgers.
            db.execute("CREATE TABLE IF NOT EXISTS usage (attempt_id INTEGER PRIMARY KEY, total_tokens INTEGER)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def reserve(self, tokens, now):
        delay, _ = self.reserve_attempt(tokens, now)
        return delay

    def reserve_attempt(self, tokens, now, *, keep_estimate=True):
        """Return the wait in seconds and the row ID of a successful reservation."""
        if tokens > self.limits.tpm:
            raise ContextLimit(tokens, self.limits.tpm)
        local = datetime.fromtimestamp(now, ZoneInfo("America/Los_Angeles"))
        midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            daily, = db.execute("SELECT count(*) FROM attempts WHERE at >= ?",
                                (midnight.timestamp(),)).fetchone()
            if daily >= self.limits.rpd:
                raise QuotaPause((midnight + timedelta(days=1)).timestamp())
            rows = db.execute("""
                SELECT at, tokens, coalesce(total_tokens, tokens)
                FROM attempts LEFT JOIN usage ON attempt_id = attempts.rowid
                WHERE at > ? ORDER BY at
            """, (now - 60,)).fetchall()
            used = sum(max(estimate, actual) if keep_estimate else actual for _, estimate, actual in rows)
            if len(rows) >= self.limits.rpm or tokens + used > self.limits.tpm:
                return rows[0][0] + 60 - now, None
            attempt_id = db.execute("INSERT INTO attempts VALUES (?,?)", (now, tokens)).lastrowid
        return 0, attempt_id

    def record_usage(self, attempt_id, total_tokens):
        with self.connect() as db:
            db.execute("INSERT INTO usage VALUES (?,?)", (attempt_id, total_tokens))


class ChatProvider:
    def __init__(self, base_url, model, key=None, quota=None, client=None):
        self.deadline = None
        self.base_url, self.model = base_url.rstrip("/"), model
        self.key, self.quota = key, quota
        self.client = client or httpx.Client(timeout=90)

    @classmethod
    def gemini_free(cls, ledger, limits, *, model):
        return cls(GEMINI_URL, model, os.environ["GEMINI_API_KEY"], Quota(ledger, limits))

    def complete(self, messages, tools, decoding, audit, *, previous_prompt=None):
        payload = dict(model=self.model, messages=messages, tools=tools, **decoding)
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        unavailable_delays = iter((30, 60, 120, 300))
        other_delays = iter((1, 2, 4))
        if self.quota:
            check_deadline(self.deadline)
            tpm = self.quota.limits.tpm
            expected = estimate_prompt_tokens(messages, tools, previous_prompt)
            if expected > tpm:
                raise ContextLimit(expected, tpm)
            size = len(json.dumps(payload, ensure_ascii=False).encode())
            gemma = self.model.startswith("gemma-")
            # A request that fits may still need the entire minute for its reservation.
            estimate = min(tpm, math.ceil(size / 4) if gemma else size)
        while True:
            check_deadline(self.deadline)
            if self.quota:
                while True:
                    delay, attempt_id = self.quota.reserve_attempt(estimate, time.time(), keep_estimate=not gemma)
                    if attempt_id is not None:
                        break
                    wait_until(time.time() + delay, "Minute quota", self.deadline, audit)
            audit("request", payload)
            try:
                options = {}
                if self.deadline is not None:
                    check_deadline(self.deadline)
                    remaining = self.deadline - time.time()
                    options["timeout"] = httpx.Timeout(**{
                        key: min(value, remaining) if value is not None else remaining
                        for key, value in self.client.timeout.as_dict().items()
                    })
                response = self.client.post(self.base_url + "/chat/completions",
                                            headers=headers, json=payload, **options)
            except httpx.TransportError as exc:
                audit("transport_error", {"type": type(exc).__name__})
                reason = type(exc).__name__
                retry_after = None
            else:
                audit("http_response", {"at": timestamp(time.time()), "status": response.status_code,
                                        "body": response.text})
                if response.is_success:
                    try:
                        data = response.json()
                        usage = data.get("usage", {})
                        if self.base_url == GEMINI_URL.rstrip("/"):
                            if not all(type(usage.get(k)) is int and usage[k] >= 0
                                       for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
                                raise InfrastructureError("Incomplete Gemini usage fields")
                        if self.quota and type(usage.get("total_tokens")) is int and usage["total_tokens"] >= 0:
                            self.quota.record_usage(attempt_id, usage["total_tokens"])
                        choice = data["choices"][0]
                        message = choice["message"]
                        return ChatReply(message, usage, data.get("model"), choice.get("finish_reason"),
                                         reported_effort(choice, message, data, usage))
                    except (KeyError, IndexError, TypeError, ValueError) as exc:
                        raise InfrastructureError("Malformed provider envelope") from exc
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise InfrastructureError(f"Provider HTTP {response.status_code}")
                reason = f"Provider HTTP {response.status_code}"
                if response.status_code == 503:
                    delay = next(unavailable_delays, None)
                    if delay is None:
                        raise InfrastructureError("Provider HTTP 503 retries exhausted")
                    wait_until(time.time() + delay, reason, self.deadline, audit)
                    continue
                retry_after = response.headers.get("Retry-After")
            delay = next(other_delays, None)
            if delay is None:
                raise InfrastructureError(f"{reason}: retries exhausted")
            if retry_after is not None:
                try:
                    requested = float(retry_after)
                except ValueError:
                    requested = math.nan
                if math.isfinite(requested):
                    delay = max(0, requested)
                    if delay > 60:
                        raise QuotaPause(time.time() + delay)
            wait_until(time.time() + delay, reason, self.deadline, audit)
