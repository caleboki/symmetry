"""Run or preview the registered pilot grid for one model and tag."""
import argparse
import fcntl
import json
import math
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from symworlds.agent.loop import run_session
from symworlds.agent.provider import (ChatProvider, DeadlineReached, GEMINI_URL, InfrastructureError,
                                      Limits, QuotaPause, check_deadline, generated_tokens, timestamp, wait_until)
from symworlds.agent.scripted import Scripted
from symworlds.agent.session_log import session_path
from symworlds.pilot import SEEDS, grid, session_decoding, session_token_budget


def session_usage(path):
    usages = []
    attempts = 0
    truncated = []
    efforts = {}
    unknown_finish = 0
    largest = None
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                if event["kind"] == "request":
                    attempts += 1
                if event["kind"] == "assistant":
                    data = event["data"]
                    usage = data["usage"]
                    usages.append(usage)
                    number = len(usages)
                    prompt = usage.get("prompt_tokens")
                    generated = generated_tokens(usage)
                    if prompt is not None:
                        tokens = prompt + generated
                        if largest is None or tokens > largest["total_tokens"]:
                            largest = dict(response=number, round=data["round"], total_tokens=tokens,
                                           prompt_tokens=prompt, generated_tokens=generated)
                    reason = data.get("finish_reason")
                    if reason is None:
                        unknown_finish += 1
                    elif reason.lower() in ("length", "max_tokens", "max_output_tokens"):
                        truncated.append(dict(response=number, round=data["round"], finish_reason=reason))
                    effort = data.get("reasoning_effort")
                    if effort is not None:
                        efforts[effort] = efforts.get(effort, 0) + 1
    def total(key):
        return sum(u[key] for u in usages) if all(key in u for u in usages) else None
    generated = sum(generated_tokens(u) for u in usages)
    return dict(request_attempts=attempts, responses=len(usages), prompt_tokens=total("prompt_tokens"),
                completion_tokens=total("completion_tokens"), total_tokens=total("total_tokens"),
                generated_tokens=generated, budget_tokens=generated, largest_request=largest,
                max_prompt_tokens=max((u["prompt_tokens"] for u in usages if "prompt_tokens" in u), default=None),
                max_generated_tokens=max(map(generated_tokens, usages), default=None),
                truncated_replies=truncated, unknown_finish_reasons=unknown_finish,
                reported_reasoning_effort=efforts or None)


def propose_pilot_budget(path, sessions, model):
    """Propose the registered allowance from the calibration maximum."""
    maximum = max(s["generated_tokens"] for s in sessions)
    proposal = 50 * math.ceil(1.5 * maximum / 50)
    finished = sum(s["status"] == "complete" for s in sessions)
    truncated = sum(len(s["truncated_replies"]) for s in sessions)
    allowance = f"{proposal} generated tokens per pilot session across all setups"
    evidence = (f"Maximum across five {model} calibration sessions with seed 101. "
                f"{finished} final submissions and {truncated} truncated replies.")
    row = (f"| {date.today().isoformat()} | Pending Caleb's approval | {allowance} "
           f"(1.5 × the calibration maximum of {maximum}, rounded up to the next multiple of 50) | {evidence} |")
    if not maximum:
        print("No generated tokens recorded. A pilot budget cannot be estimated.")
        return
    with path.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        existing = file.read()
        if not any(allowance in line and f"calibration maximum of {maximum}," in line
                   and evidence in line for line in existing.splitlines()):
            if "## Proposed pilot budget" not in existing:
                file.write("\n## Proposed pilot budget\n\n| Date | Status | Proposal | Evidence |\n| --- | --- | --- | --- |\n")
            file.write(row + "\n")
    print(f"Calibration proposal: {proposal} generated tokens per session. See {path} for approval status.")


def parse_deadline(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (ValueError, OverflowError, OSError) as exc:
        raise argparse.ArgumentTypeError("Use an ISO 8601 date and time, optionally with a UTC offset") from exc


def run(args, provider=None):
    try:
        return run_grid(args, provider)
    except DeadlineReached as exc:
        print(f"[{timestamp(time.time())}] {exc}. Stopping with journal progress saved.", flush=True)
        return 124


def run_grid(args, provider):
    if not args.dry_run:
        check_deadline(args.deadline)
    seeds = args.seeds or list(SEEDS[args.tag])
    other_tag = "pilot" if args.tag == "calibration" else "calibration"
    if set(seeds).intersection(SEEDS[other_tag]):
        raise ValueError(f"Seed overlaps the reserved {other_tag} seeds")
    plan = list(grid(seeds))[:args.limit]
    budget = session_token_budget(args.model, args.tag)
    decoding = session_decoding(args.model)
    calibration = []
    print(f"{args.model} {args.tag}, {len(plan)} sessions, {decoding}, session budget {budget}",
          flush=True)
    gemini = (args.model.startswith(("gemini-", "gemma-")) and
              (args.base_url is None or args.base_url.rstrip("/") == GEMINI_URL.rstrip("/")))
    if not args.dry_run and provider is None:
        if gemini:
            if not all((args.rpm, args.tpm, args.rpd)):
                raise ValueError("Supply --rpm, --tpm and --rpd from the free project's AI Studio limits")
            if not os.environ.get("GEMINI_API_KEY"):
                raise ValueError("Set GEMINI_API_KEY for the free project")
            if "/" in args.model or "\\" in args.model:
                raise ValueError("Use a bare Gemini model ID")
            ledger = args.ledger or ROOT / f"quota.sqlite.{args.model}"
            provider = ChatProvider.gemini_free(ledger, Limits(args.rpm, args.tpm, args.rpd), model=args.model)
        elif args.model.startswith("scripted_"):
            mode = args.model.removeprefix("scripted_")
            if mode not in ("oracle", "asf", "newton", "missing", "invalid_json", "timeout", "over_budget"):
                raise ValueError("Unknown scripted provider")
            provider = Scripted(mode)
        elif args.base_url:
            provider = ChatProvider(args.base_url, args.model)
        else:
            raise ValueError("Supply --base-url for the vLLM server")
    if isinstance(provider, ChatProvider):
        provider.deadline = args.deadline
    for i, (world, strength, setup, seed) in enumerate(plan, 1):
        path = session_path(args.root, args.model, args.tag, world.label(), setup, seed)
        print(f"[{i}/{len(plan)}] {world.label()} strength={strength:g} {setup} seed={seed}", flush=True)
        if args.dry_run:
            continue
        while True:
            check_deadline(args.deadline)
            try:
                result = run_session(provider, world, setup, seed, args.tag, root=args.root,
                                     decoding=decoding, token_budget=budget, deadline=args.deadline)
                break
            except DeadlineReached:
                print(json.dumps(session_usage(path)), flush=True)
                raise
            except InfrastructureError as exc:
                if isinstance(exc, QuotaPause):
                    wake_at = exc.resume_at
                    reason = f"Quota pause until {timestamp(wake_at)}"
                    exit_code = 0
                else:
                    wake_at = time.time() + 600
                    reason = f"Infrastructure interruption: {exc}"
                    exit_code = 1
                print(json.dumps(session_usage(path)), flush=True)
                if not args.keep_going:
                    print(f"{reason}. Resume with the same arguments.", flush=True)
                    return exit_code
                wait_until(wake_at, f"{reason} ({path})", args.deadline)
        summary = {**result, **session_usage(path)}
        print(json.dumps(summary), flush=True)
        if args.tag == "calibration" and gemini and seeds == [101] and i <= 5:
            calibration.append(summary)
            if len(calibration) == 5:
                propose_pilot_budget(ROOT.parent / "AMENDMENTS.md", calibration, args.model)
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="gemini-3.5-flash-lite", help="Model ID sent to the provider (default: %(default)s)")
    p.add_argument("--tag", required=True, choices=["calibration", "pilot"])
    p.add_argument("--seeds", type=int, nargs="+", help="Defaults to 101 for calibration and 1 2 3 for pilot")
    p.add_argument("--limit", type=int, help="Use the first N grid entries, including completed sessions")
    p.add_argument("--root", type=Path, default=ROOT / "runs")
    p.add_argument("--ledger", type=Path, help="Gemini quota database (defaults to a separate ledger per model)")
    for flag in ("rpm", "tpm", "rpd"):
        p.add_argument("--" + flag, type=int, default=os.environ.get("GEMINI_" + flag.upper()))
    p.add_argument("--base-url", help="OpenAI compatible vLLM base URL")
    p.add_argument("--keep-going", action="store_true", help="Resume interrupted sessions after waiting")
    p.add_argument("--deadline", type=parse_deadline, metavar="ISO_DATETIME",
                   help="Stop at this date and time (local time unless an offset is supplied), exit code 124")
    p.add_argument("--dry-run", action="store_true", help="Print selected sessions without contacting a provider")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    seeds = args.seeds or SEEDS[args.tag]
    if (args.limit is not None and args.limit < 0) or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        p.error("Use a nonnegative limit and unique nonnegative seeds")
    try:
        return run(args)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
