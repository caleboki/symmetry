"""Run or preview the registered pilot grid for one model and tag."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from symworlds.agent.loop import run_session
from symworlds.agent.provider import ChatProvider, GEMINI_MODEL, InfrastructureError, Limits, QuotaPause, generated_tokens
from symworlds.agent.scripted import Scripted
from symworlds.agent.session_log import session_path
from symworlds.pilot import DECODING, SESSION_TOKENS, grid


def session_usage(path):
    usages = []
    attempts = 0
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                if event["kind"] == "request":
                    attempts += 1
                if event["kind"] == "assistant":
                    usages.append(event["data"]["usage"])
    def total(key):
        return sum(u[key] for u in usages) if all(key in u for u in usages) else None
    return dict(request_attempts=attempts, responses=len(usages), prompt_tokens=total("prompt_tokens"),
                completion_tokens=total("completion_tokens"), total_tokens=total("total_tokens"),
                budget_tokens=sum(generated_tokens(u) for u in usages))


def run(args, provider=None):
    plan = list(grid(args.seeds))[:args.limit]
    print(f"{args.model} {args.tag}, {len(plan)} sessions, {DECODING}, session budget {SESSION_TOKENS}",
          flush=True)
    if not args.dry_run and provider is None:
        if args.model == GEMINI_MODEL:
            if not all((args.rpm, args.tpm, args.rpd)):
                raise ValueError("Supply --rpm, --tpm and --rpd from the free project's AI Studio limits")
            if not os.environ.get("GEMINI_API_KEY"):
                raise ValueError("Set GEMINI_API_KEY for the free project")
            provider = ChatProvider.gemini_free(args.ledger, Limits(args.rpm, args.tpm, args.rpd))
        elif args.model.startswith("scripted_"):
            mode = args.model.removeprefix("scripted_")
            if mode not in ("oracle", "asf", "newton", "missing", "invalid_json", "timeout", "over_budget"):
                raise ValueError("Unknown scripted provider")
            provider = Scripted(mode)
        elif args.base_url:
            provider = ChatProvider(args.base_url, args.model)
        else:
            raise ValueError("Supply --base-url for the vLLM server")
    for i, (world, strength, setup, seed) in enumerate(plan, 1):
        path = session_path(args.root, args.model, args.tag, world.label(), setup, seed)
        print(f"[{i}/{len(plan)}] {world.label()} strength={strength:g} {setup} seed={seed}", flush=True)
        if args.dry_run:
            continue
        try:
            result = run_session(provider, world, setup, seed, args.tag, root=args.root,
                                 decoding=DECODING, token_budget=SESSION_TOKENS)
        except QuotaPause as exc:
            reset = datetime.fromtimestamp(exc.resume_at, timezone.utc).isoformat()
            print(f"Quota pause until {reset}. Resume with the same arguments.", flush=True)
            print(json.dumps(session_usage(path)), flush=True)
            return 0
        except InfrastructureError as exc:
            print(f"Infrastructure interruption: {exc}", file=sys.stderr)
            print(json.dumps(session_usage(path)), flush=True)
            return 1
        print(json.dumps({**result, **session_usage(path)}), flush=True)
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=GEMINI_MODEL)
    p.add_argument("--tag", required=True, choices=["calibration", "pilot"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--limit", type=int, help="Use the first N grid entries, including completed sessions")
    p.add_argument("--root", type=Path, default=ROOT / "runs")
    p.add_argument("--ledger", type=Path, default=ROOT / "quota.sqlite")
    for flag in ("rpm", "tpm", "rpd"):
        p.add_argument("--" + flag, type=int, default=os.environ.get("GEMINI_" + flag.upper()))
    p.add_argument("--base-url", help="OpenAI compatible vLLM base URL")
    p.add_argument("--dry-run", action="store_true", help="Print selected sessions without contacting a provider")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if (args.limit is not None and args.limit < 0) or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use a nonnegative limit and unique nonnegative seeds")
    try:
        return run(args)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
