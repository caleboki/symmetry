"""Run one resumable session, with the same experimental protocol for every provider."""
import hashlib
import json
import math
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from jsonschema import ValidationError

from ..simulator import Lab
from .protocol import prompt, tools_for, validate_submission
from .provider import InfrastructureError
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


def run_session(provider, world, setup, seed, tag, *, root="runs", decoding, token_budget):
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
            raise ValueError("Session configuration or software version differs from journal")
        messages = [{"role": "system", "content": system}, round_message(0, 0)]
        index, spent = 0, 0
        pending = []
        # Replay committed messages and simulator checkpoints, never reissue a committed tool.
        for event in events:
            data = event["data"]
            if event["kind"] == "end":
                return data
            if event["kind"] == "assistant":
                messages.append(data["message"])
                spent += data["usage"]["completion_tokens"]
                pending = list(data["message"].get("tool_calls") or [])
            if event["kind"] == "tool":
                messages.append(data["message"])
                lab.calls_used = data["used"]
                lab.rng.bit_generator.state = data["rng"]
                pending.pop(0)
                if data.get("submission") and data["round"] < 8:
                    index += 1
                    messages.append(round_message(index, lab.calls_used))
                elif data.get("submission"):
                    index = 9

        def finish(status):
            result = dict(status=status, calls_used=lab.calls_used, round=min(index, 8))
            append("end", result)
            return result

        # If an interruption occurred between a terminal assistant message and the
        # end event, commit the same outcome without giving the agent another turn.
        last = events[-1]
        if last["kind"] == "assistant" and not pending:
            return finish("missing_submission")
        if last["kind"] == "invalid":
            return finish("invalid_code")

        while index <= 8:
            if not pending:
                if spent >= token_budget:
                    return finish("missing_submission")
                settings = dict(decoding, max_tokens=min(decoding["max_tokens"], token_budget - spent))
                available = tools_for(setup, initial=index == 0)
                append("prompt", dict(messages=messages, tools=available, decoding=settings, round=index))
                try:
                    msg, usage, model = provider.complete(messages, available, settings, append)
                except InfrastructureError as exc:
                    append("interrupted", {"reason": str(exc)})
                    raise
                except TimeoutError:
                    return finish("timeout")
                if not isinstance(usage.get("completion_tokens"), int):
                    raise InfrastructureError("Missing provider completion token accounting")
                append("assistant", dict(message=msg, usage=usage, model=model, round=index))
                messages.append(msg)
                spent += usage["completion_tokens"]
                pending = list(msg.get("tool_calls") or [])
                if not pending:
                    return finish("missing_submission")

            call = pending[0]
            submission = None
            try:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"], parse_float=finite_number,
                                  parse_constant=finite_number)
                call_id = call["id"]
                if name == "submit":
                    if len(messages[-1].get("tool_calls", [])) != 1 or len(pending) != 1:
                        raise ValueError("Submit in a separate message")
                    validate_submission(args, final=index == 8)
                    submission = args
                    output = {"recorded": True}
                else:
                    if index == 0:
                        raise ValueError("Submit the prior before experiments")
                    try:
                        output = experiment(lab, name, args, setup)
                    except (ValueError, ValidationError) as exc:
                        output = {"error": str(exc), "remaining": 16 - lab.calls_used}
            except (ValueError, SyntaxError, ArithmeticError, TypeError, KeyError, ValidationError) as exc:
                append("invalid", {"reason": str(exc), "round": index})
                return finish("invalid_code")
            reply = dict(role="tool", tool_call_id=call_id, content=json.dumps(output, allow_nan=False))
            append("tool", dict(name=name, arguments=args, message=reply, round=index,
                                used=lab.calls_used, rng=lab.rng.bit_generator.state, submission=submission))
            pending.pop(0)
            messages.append(reply)
            if submission:
                index += 1
                if index <= 8:
                    messages.append(round_message(index, lab.calls_used))
        return finish("complete")
