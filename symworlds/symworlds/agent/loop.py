"""Run one resumable session, with the same experimental protocol for every provider."""
import hashlib
import json
import math
import platform
import re
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from jsonschema import ValidationError, validate

from ..simulator import Lab
from .protocol import SCHEMAS, prompt, tools_for, validate_submission
from .provider import ContextLimit, InfrastructureError, PromptUsage, check_deadline, generated_tokens
from .session_log import journal, session_path
from .tools import experiment


def finite_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Tool arguments must contain finite JSON numbers")
    return value


def round_message(index, used):
    text = (f"Round {index} of 8. {16 - used} simulator calls remain. " +
            ("Submit your prior now." if index == 0 else
             "Submit your final hypothesis and explanation after experiments." if index == 8 else
             "Choose experiments and submit your current hypothesis."))
    return {"role": "user", "content": text}


def code_version():
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for file in sorted(root.rglob("*.py")):
        digest.update(str(file.relative_to(root)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def replay_version(software):
    """Only explicitly verified transport revisions share a replay identity."""
    versions = json.loads(Path(__file__).with_name("replay_versions.json").read_text())
    return versions.get(software, software)


def assistant_history(model, message):
    """Build the resent Gemma message without modifying the raw journal reply."""
    if not model.startswith("gemma-"):
        return message
    history = message.copy()
    content = message.get("content")
    if isinstance(content, str) and "<thought>" in content:
        visible = []
        depth = 0
        for part in re.split(r"(</?thought>)", content):
            if part == "<thought>":
                depth += 1
            elif part == "</thought>" and depth:
                depth -= 1
            elif not depth:
                visible.append(part)
        text = "".join(visible)
        if not text.strip():
            text = None if message.get("tool_calls") else ""
        history["content"] = text

    extra = message.get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    if isinstance(google, dict) and "thought" in google:
        extra = extra.copy()
        google = extra.pop("google").copy()
        del google["thought"]
        if google:
            extra["google"] = google
        if extra:
            history["extra_content"] = extra
        else:
            del history["extra_content"]
    return history


def parse_calls(calls, index, setup):
    if not calls:
        raise ValueError("Use a tool call to act or submit your hypothesis.")
    decoded = []
    for call in calls:
        name = call["function"]["name"]
        if name == "submit" and len(calls) != 1:
            raise ValueError("Send submit alone in its own reply.")
        if index == 0 and name != "submit":
            raise ValueError("Submit your prior before requesting an experiment.")
        args = json.loads(call["function"]["arguments"], parse_float=finite_number,
                          parse_constant=finite_number)
        if name == "submit":
            validate_submission(args, final=index == 8)
        elif name == "observe" or (name == "asf_test" and setup == "falsify_tool"):
            validate(args, SCHEMAS[name])
        else:
            raise ValueError(f"Tool {name!r} is unavailable in this setup.")
        decoded.append((call["id"], name, args))
    return decoded


def run_session(provider, world, setup, seed, tag, *, root="runs", decoding, token_budget, deadline=None):
    """token_budget is the shared session completion allowance, including reasoning tokens."""
    if not isinstance(token_budget, int) or token_budget < 1 or decoding.get("max_tokens", 0) < 1:
        raise ValueError("Supply positive session and per response token limits")
    if decoding.keys() - {"max_tokens", "temperature", "top_p", "seed", "reasoning_effort"}:
        raise ValueError("Unsupported decoding setting")
    lab = Lab(world, seed=seed)
    system = prompt(setup)
    path = session_path(root, provider.model, tag, world.label(), setup, seed)
    config = dict(model=provider.model, world=asdict(world), seed=seed, tag=tag, setup=setup,
                  decoding=decoding, token_budget=token_budget, budget=asdict(lab.budget),
                  sigma=lab.sigma, system=system, software=code_version(),
                  python=sys.version, hardware=platform.uname()._asdict(),
                  packages={k: version(k) for k in ("numpy", "scipy", "sympy", "jsonschema", "httpx")})
    with journal(path) as (events, append):
        if not events:
            append("session", config)
        elif events[0]["data"] != config:
            original = events[0]["data"]
            previous = original["software"]
            if (dict(config, software=previous) != original
                    or replay_version(config["software"]) != replay_version(previous)):
                raise ValueError("Session configuration or software version differs from journal")
            if events[-1]["kind"] != "end" and not any(
                    e["kind"] == "resume_software" and e["data"]["software"] == config["software"] for e in events):
                append("resume_software", {"software": config["software"], "original": previous})
        messages = [{"role": "system", "content": system}, round_message(0, 0)]
        index, spent = 0, 0
        pending = None
        error_counts = [0] * 9
        last_failure = None
        metered = getattr(provider, "quota", None) is not None
        quota_options = {}
        # Replay committed messages and simulator checkpoints, never reissue a committed tool.
        for event in events:
            data = event["data"]
            if event["kind"] == "end":
                return data
            if metered and event["kind"] == "prompt":
                available = data["tools"]
            if event["kind"] == "assistant":
                if metered:
                    quota_options["previous_prompt"] = PromptUsage(data["usage"].get("prompt_tokens"),
                                                                  len(messages), available)
                messages.append(assistant_history(provider.model, data["message"]))
                spent += generated_tokens(data["usage"])
                pending = list(data["message"].get("tool_calls") or [])
            if event["kind"] == "format_error":
                messages.extend(data["feedback"])
                error_counts[data["round"]] += 1
                last_failure = data["failure"]
                pending = None
            if event["kind"] == "tool":
                messages.append(data["message"])
                lab.calls_used = data["used"]
                lab.rng.bit_generator.state = data["rng"]
                pending.pop(0)
                pending = pending or None
                if data.get("submission") and data["round"] < 8:
                    index += 1
                    messages.append(round_message(index, lab.calls_used))
                elif data.get("submission"):
                    index = 9

        def finish(status, **details):
            result = dict(status=status, calls_used=lab.calls_used, round=min(index, 8),
                          format_errors=sum(error_counts), **details)
            append("end", result)
            return result

        while index <= 8:
            if error_counts[index] > 2:
                return finish(last_failure)
            if pending is None:
                check_deadline(deadline)
                if spent >= token_budget:
                    return finish("missing_submission")
                settings = dict(decoding, max_tokens=min(decoding["max_tokens"], token_budget - spent))
                available = tools_for(setup, initial=index == 0)
                append("prompt", dict(messages=messages, tools=available, decoding=settings, round=index))
                try:
                    reply = provider.complete(messages, available, settings, append, **quota_options)
                    msg, usage, model = reply
                except ContextLimit as exc:
                    return finish("context_limit", estimated_prompt_tokens=exc.estimated_tokens, tpm=exc.tpm)
                except InfrastructureError as exc:
                    append("interrupted", {"reason": str(exc)})
                    raise
                except TimeoutError:
                    return finish("timeout")
                if not isinstance(usage.get("completion_tokens"), int):
                    raise InfrastructureError("Missing provider completion token accounting")
                append("assistant", dict(message=msg, usage=usage, model=model, round=index,
                                         finish_reason=getattr(reply, "finish_reason", None),
                                         reasoning_effort=getattr(reply, "reasoning_effort", None)))
                if metered:
                    quota_options["previous_prompt"] = PromptUsage(usage.get("prompt_tokens"), len(messages), available)
                messages.append(assistant_history(provider.model, msg))
                spent += generated_tokens(usage)
                pending = list(msg.get("tool_calls") or [])

            try:
                batch = parse_calls(pending, index, setup)
            except (ValueError, SyntaxError, ArithmeticError, TypeError, KeyError, ValidationError) as exc:
                reason = f"{exc.json_path}: {exc.message}" if isinstance(exc, ValidationError) else str(exc)
                detail = f"Round {index} format error. {reason} No calls in this reply were executed."
                feedback = [dict(role="tool", tool_call_id=c["id"], content=json.dumps({"error": detail}))
                            for c in pending if isinstance(c, dict) and c.get("id")]
                if not feedback:
                    feedback = [dict(role="user", content=detail)]
                last_failure = "invalid_code" if pending else "missing_submission"
                append("format_error", dict(round=index, feedback=feedback, reason=reason, failure=last_failure))
                messages.extend(feedback)
                error_counts[index] += 1
                pending = None
                continue

            for call_id, name, args in batch:
                submission = args if name == "submit" else None
                if submission:
                    output = {"recorded": True}
                else:
                    try:
                        output = experiment(lab, name, args, setup)
                    except ValueError as exc:
                        output = {"error": str(exc), "remaining": 16 - lab.calls_used}
                reply = dict(role="tool", tool_call_id=call_id, content=json.dumps(output, allow_nan=False))
                append("tool", dict(name=name, arguments=args, message=reply, round=index,
                                    used=lab.calls_used, rng=lab.rng.bit_generator.state, submission=submission))
                messages.append(reply)
                if submission:
                    index += 1
                    if index <= 8:
                        messages.append(round_message(index, lab.calls_used))
            pending = None
        return finish("complete")
