"""Descriptive analysis of one model and run tag."""
import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from symworlds.agent.loop import replay_version
from symworlds.agent.protocol import SETUPS
from symworlds.pilot import WORLDS
from symworlds.scoring import pass3, score_session

RECOVERY = ("mechanism_recovery", "structural_recovery", "parameter_recovery")
CLAIMS = ("canonical_attraction", "false_symmetry", "symmetry_identification", "hallucination",
          "incoherent", "extra_present", "extra_aligned", "python_consistent", "trajectory_within_tolerance")
FAMILIES = ("inverse_square", "linear", "fractional", "screened", "other")
METRICS = (*RECOVERY, *CLAIMS, "force_nmse", "trajectory_nmse", "belief_revision_latency",
           "format_errors", "failure_rate", "pass3", *("initial_" + name for name in FAMILIES))


def read_sessions(root, model, tag):
    sessions = []
    seen = set()
    protocol = None
    strength_for = {(w.law, w.eps): s for w, s in WORLDS}
    for path in sorted((root / model / tag).glob("*/*/seed*.jsonl")):
        with path.open("rb") as stream:
            header = stream.readline()
        if not header.endswith(b"\n"):
            raise ValueError(f"Incomplete session header: {path}")
        config = json.loads(header)["data"]
        if (config["model"], config["tag"]) != (model, tag):
            raise ValueError(f"Journal header does not match its model and tag: {path}")
        settings = [config[k] for k in ("decoding", "token_budget", "budget", "sigma")]
        settings.append(replay_version(config["software"]))
        if protocol is not None and protocol != settings:
            raise ValueError("Selected sessions use different protocol settings or software")
        protocol = settings
        world = config["world"]
        identity = json.dumps(world, sort_keys=True), config["seed"], config["setup"]
        if identity in seen:
            raise ValueError(f"Duplicate journal for the same configuration: {path}")
        seen.add(identity)
        strength = strength_for[world["law"], world["eps"]]
        score = score_session(path, strength)
        sessions.append(dict(world=world, strength=strength, seed=config["seed"], setup=config["setup"],
                             path=str(path), **score))
    return sessions


def metric_value(row, metric):
    if metric == "format_errors":
        return row[metric]
    if row.get("rerun"):
        return None
    if metric in RECOVERY:
        return row.get(metric, False)
    if metric == "failure_rate":
        return row["status"] != "complete"
    if metric.startswith("initial_"):
        family = row.get("initial_preferred_law")
        return None if family is None else family == metric.removeprefix("initial_")
    return row.get(metric)


def indexed(rows):
    return {(json.dumps(r["world"], sort_keys=True), r["seed"]): r for r in rows}


def samples(left, right, metric):
    """Strata contain seed values or within seed differences. Pass^3 uses worlds as units."""
    by_world = defaultdict(list)
    for key in sorted(left if right is None else left.keys() & right.keys()):
        name = "mechanism_recovery" if metric == "pass3" else metric
        a = metric_value(left[key], name)
        b = 0 if right is None else metric_value(right[key], name)
        if a is not None and b is not None:
            by_world[key[0]].append((float(a), float(b)))
    if metric == "pass3":
        world_values = []
        for pairs in by_world.values():
            if len(pairs) >= 3:
                c1, c2 = np.sum(pairs, axis=0).astype(int)
                world_values.append(pass3(c1, len(pairs)) - pass3(c2, len(pairs)))
        return [world_values] if world_values else []
    return [[a-b for a, b in pairs] for pairs in by_world.values()]


def interval(strata, draws, rng):
    n = sum(map(len, strata))
    if not n:
        return dict(n=0, mean=None, low=None, high=None)
    replicates = np.zeros(draws)
    for group in strata:
        replicates += rng.choice(group, size=(draws, len(group)), replace=True).sum(axis=1)
    low, high = np.percentile(replicates / n, [2.5, 97.5])
    return dict(n=n, mean=sum(map(sum, strata)) / n, low=float(low), high=float(high))


def analyze(rows, draws=5000, seed=20261202):
    rng = np.random.default_rng(seed)
    totals, estimates, paired = {}, [], []
    setups = [s for s in SETUPS if any(r["setup"] == s for r in rows)]
    for setup in setups:
        selected = [r for r in rows if r["setup"] == setup]
        failures = Counter(r["status"] for r in selected if r["status"] != "complete" and not r.get("rerun"))
        totals[setup] = dict(sessions=len(selected), failures=dict(failures),
                             infrastructure_interruptions=sum(bool(r.get("rerun")) for r in selected),
                             format_errors=sum(r["format_errors"] for r in selected))
    for strength in [None, 0., .05, .5]:
        selected = [r for r in rows if strength is None or r["strength"] == strength]
        groups = {s: indexed([r for r in selected if r["setup"] == s]) for s in setups}
        for metric in METRICS:
            for setup in setups:
                stat = interval(samples(groups[setup], None, metric), draws, rng)
                estimates.append(dict(setup=setup, strength=strength, metric=metric, **stat))
            for reference, comparison in itertools.combinations(setups, 2):
                differences = samples(groups[comparison], groups[reference], metric)
                stat = interval(differences, draws, rng)
                paired.append(dict(reference=reference, comparison=comparison, strength=strength,
                                   metric=metric, **stat))
    return dict(bootstrap_draws=draws, bootstrap_seed=seed, counts=totals, estimates=estimates,
                paired_comparison_minus_reference=paired, sessions=rows)


def plot_metrics(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
        for setup in report["counts"]:
            points = [p for p in report["estimates"] if p["metric"] == metric and p["setup"] == setup
                      and p["strength"] is not None and p["n"]]
            if points:
                x = [100*p["strength"] for p in points]
                line, = ax.plot(x, [p["mean"] for p in points], marker="o", label=setup.replace("_", " "))
                ax.vlines(x, [p["low"] for p in points], [p["high"] for p in points],
                          color=line.get_color(), alpha=.65)
        if ax.lines:
            ax.legend(frameon=False)
        else:
            ax.text(.5, .5, "No eligible observations", ha="center", transform=ax.transAxes)
        ax.set(xlabel="Effective strength (%)", ylabel=metric.replace("_", " "),
               xlim=(-2, 52), xticks=[0, 5, 50])
        if metric in (*RECOVERY, *CLAIMS, "failure_rate", "pass3") or metric.startswith("initial_"):
            ax.set_ylim(-.025, 1.025)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        fig.savefig(output / (metric + ".png"), dpi=150)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "runs")
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True, choices=["calibration", "pilot"])
    p.add_argument("--out", type=Path, help="Report directory for this model and tag")
    p.add_argument("--draws", type=int, default=5000)
    p.add_argument("--bootstrap-seed", type=int, default=20261202)
    args = p.parse_args(argv)
    if args.draws < 1 or args.bootstrap_seed < 0:
        p.error("Use positive draws and a nonnegative bootstrap seed")
    rows = read_sessions(args.root, args.model, args.tag)
    if not rows:
        p.error("No journals found for the selected model and tag")
    report = analyze(rows, args.draws, args.bootstrap_seed)
    report.update(model=args.model, tag=args.tag)
    out = args.out or ROOT / "results" / args.model / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_metrics(report, out)
    print(f"{len(rows)} sessions. Descriptive results written to {out}")


if __name__ == "__main__":
    main()
