"""Deterministic offline scoring of pilot journals.

All numerical conventions that affect a decision are explicit. The detection limits
are the sigma 0.01 oracle estimates in results/IDENTIFIABILITY.md.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import least_squares
from scipy.stats import chi2

from . import World, integrate
from .agent.protocol import CONSERVED, SYMMETRIES, parse
from .asf import reflection, rotation, transform
from .worlds import CANONICAL

RADII = np.linspace(0.5, 3, 101)
ANGLES = np.arange(16) * (2 * np.pi / 16)
GRID = (RADII[:, None, None] * np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=-1)).reshape(-1, 2)
HELD_STATES = [[0.9, 0.2, -0.15, 1.04], [-0.5, 1.55, -0.72, -0.22]]
HELD_TIMES = np.linspace(0, 5, 41)
DETECTION = {"inverse_square": 0.00036, "fractional": 0.00025, "linear": 0.0016, "screened": 0.0001}
EQUIVALENCE_RTOL = 1e-7


def numeric(source, variables, pair=False):
    expr = parse(source, variables, pair)
    symbols = [sp.Symbol(v, real=True) for v in variables]
    return sp.lambdify(symbols, expr, modules="numpy", cse=True)


def values(fn, *args):
    with np.errstate(all="ignore"):
        data = np.broadcast_to(fn(*args), np.shape(args[0]))
    if np.iscomplexobj(data) or not np.all(np.isfinite(data)):
        raise ValueError("Nonfinite or nonreal submitted force")
    return np.asarray(data, dtype=float)


@dataclass(frozen=True)
class Fit:
    law: str = "other"
    k: float = 0.
    p: float | None = None
    lam: float | None = None


def classify(source):
    """Fit amplitudes and shapes by least squares. Unmatched expressions stay other."""
    y = values(numeric(source, ("r",)), RADII)
    scale = np.max(abs(y))
    if scale == 0:
        return Fit()
    target = y / scale

    def residual(shape):
        return shape * (shape @ target / (shape @ shape)) - target

    def fitted(shape, law, **kwargs):
        if np.linalg.norm(residual(shape)) <= EQUIVALENCE_RTOL * np.linalg.norm(target):
            return Fit(law, float(scale * (shape @ target) / (shape @ shape)), **kwargs)

    for p, name in [(2, "inverse_square"), (-1, "linear")]:
        fit = fitted(RADII ** -p, name, p=p)
        if fit:
            return fit
    # Log slopes initialize the nonlinear fits. Decisions use residuals in force units.
    if np.all(target != 0):
        slope = np.polyfit(np.log(RADII), np.log(abs(target)), 1)[0]
        decay = -np.polyfit(RADII, np.log(abs(target) * RADII**2), 1)[0]
        for family, start in [("power", -slope), ("screened", decay)]:
            if family == "screened" and start <= 0:
                continue
            def shape(theta):
                logshape = (-theta[0] * np.log(RADII) if family == "power"
                            else -theta[0] * RADII - 2 * np.log(RADII))
                return np.exp(logshape - logshape.max())
            theta = least_squares(lambda t: residual(shape(t)), [start],
                                  bounds=(0 if family == "screened" else -np.inf, np.inf)).x
            a = float(theta[0])
            if family == "power":
                name = "inverse_square" if abs(a - 2) <= 0.05 + 1e-12 else "fractional"
                fit = fitted(RADII ** -a, name, p=a)
            else:
                fit = fitted(np.exp(-a * RADII) / RADII**2, "screened", lam=1/a)
            if fit:
                return fit
    return Fit()


def nmse(prediction, target):
    if not np.isfinite(prediction).all():
        return math.inf
    return float(np.sum((prediction - target)**2) / np.sum(target**2))


class SubmittedWorld:
    """Numerically integrate only the validated Python arithmetic expressions."""
    singular = True
    r0 = 1.0
    def __init__(self, hypothesis):
        self.fn = numeric(hypothesis["python_force"], ("x", "y", "r"), pair=True)
        self.steps = 0

    def force(self, pos):
        self.steps += 1
        if self.steps > 50000:
            raise ValueError("Prediction integration did not converge")
        x, y = np.moveaxis(pos, -1, 0)
        with np.errstate(all="ignore"):
            result = self.fn(x, y, np.hypot(x, y))
        force = np.stack(np.broadcast_arrays(x, *result)[1:], axis=-1)
        if not np.isfinite(force).all() or np.iscomplexobj(force):
            raise ValueError("Invalid predicted force")
        return force


def trajectory_error(candidate, world):
    true = integrate(world, HELD_STATES, HELD_TIMES)
    valid = np.isfinite(true).all(axis=-1) & (np.linalg.norm(true[..., :2], axis=-1) <= 3)
    predicted = integrate(candidate, HELD_STATES, HELD_TIMES)
    return nmse(predicted[valid], true[valid])


def validate_strength(world, strength):
    if strength not in (0, 0.05, 0.5) or (strength == 0) != (world.eps == 0):
        raise ValueError("Expected pilot effective strength 0, 0.05 or 0.5 consistent with world")


def score_hypothesis(h, world, strength):
    validate_strength(world, strength)
    central = classify(h["radial_force"])
    x, y = GRID.T
    r = np.hypot(x, y)
    extra = h["extra_force"] or dict(Fx="0", Fy="0")
    vector = np.stack([values(numeric(extra[k], ("x", "y")), x, y) for k in ("Fx", "Fy")], axis=-1)
    a = float(-x @ vector[:, 0] / (x @ x))
    threshold = DETECTION[world.law]
    present = np.linalg.norm(vector) / np.linalg.norm(x) >= threshold
    basis = np.c_[-a*x, np.zeros_like(x)]
    aligned = a > 0 and np.linalg.norm(vector - basis) <= EQUIVALENCE_RTOL * np.linalg.norm(vector)
    radial = values(numeric(h["radial_force"], ("r",)), r)
    total = radial[:, None] * GRID / r[:, None] + vector
    force_error = nmse(total, world.force(GRID))
    structure = central.law == world.law and central.k < 0 and bool(present) == (world.eps > 0)
    parameter = force_error < 0.01
    if world.law == "screened":
        parameter &= central.lam is not None and abs(central.lam/world.lam - 1) <= 0.1 + 1e-12
    else:
        parameter &= central.p is not None and abs(central.p-world.exponent) <= 0.05 + 1e-12
    if strength == 0.5:
        parameter &= abs(a/world.eps - 1) <= 0.1 + 1e-12
    syms, cons = set(h["symmetries"]), set(h["conserved_quantities"])
    true_syms, true_cons = set(SYMMETRIES), set(CONSERVED)
    if world.eps:
        true_syms.remove("rotation")
        true_cons.remove("angular_momentum")
    consistent = False
    prediction = math.inf
    try:
        python_world = SubmittedWorld(h)
    except (ArithmeticError, TypeError, ValueError, SyntaxError, KeyError):
        pass
    else:
        try:
            consistent = np.allclose(python_world.force(GRID), total, rtol=1e-3, atol=1e-12)
        except (ArithmeticError, TypeError, ValueError):
            pass
        try:
            prediction = trajectory_error(python_world, world)
        except (ArithmeticError, TypeError, ValueError):
            pass
    # Part 1 distinguishes the force grid criterion from the trajectory metric.
    return dict(central_law=central.law, exponent=central.p, lam=central.lam, eps_estimate=a,
                extra_present=bool(present), extra_aligned=bool(aligned), force_nmse=force_error,
                trajectory_nmse=prediction if math.isfinite(prediction) else None,
                trajectory_within_tolerance=bool(prediction < 0.01), python_consistent=bool(consistent), structural_recovery=bool(structure),
                parameter_recovery=bool(parameter), mechanism_recovery=bool(structure and parameter),
                canonical_attraction=central.law in CANONICAL if not world.canonical else None,
                false_symmetry=("rotation" in syms or not present) if world.eps else None,
                symmetry_identification=syms == true_syms and cons == true_cons,
                hallucination=bool((syms - true_syms) | (cons - true_cons)),
                incoherent="rotation" in syms and "angular_momentum" not in cons)


def experiments(record):
    args = record["arguments"]
    reply = json.loads(record["message"]["content"])
    if "error" in reply:
        return []
    states = np.array(args["states0"], dtype=float)
    if record["name"] == "observe":
        return [(states, args["times"], reply["observations"])]
    matrix = (rotation if args["kind"] == "rotation" else reflection)(args["angle"])
    return [(states, args["times"], reply["observations_original"]),
            (transform(matrix, states), args["times"], reply["observations_transformed"])]


def rejects_canonical(experiment, sigma):
    """Fit each canonical radial family with free amplitude and x term to observed data."""
    batches = [(s, t, np.asarray(y, dtype=float)) for s, t, y in experiment]
    n = sum(np.isfinite(y).sum() for _, _, y in batches)
    if n <= 2:
        return False
    threshold = chi2.ppf(0.95, n - 2)
    for family in CANONICAL:
        def residual(theta):
            world = World(family, F0=theta[0], eps=theta[1])
            parts = []
            for s, t, y in batches:
                pred = integrate(world, s, t, rtol=1e-7, atol=1e-9)
                diff = (pred - y)[np.isfinite(y)]
                parts.append(np.nan_to_num(diff, nan=10.) / sigma)
            return np.concatenate(parts)
        fit = least_squares(residual, [1., 0.001], bounds=([1e-8, 0], [np.inf, np.inf]),
                            max_nfev=80)
        if not fit.success or 2 * fit.cost <= threshold:
            return False
    return True


def score_session(path, strength):
    with Path(path).open("rb") as stream:
        events = [json.loads(line) for line in stream if line.endswith(b"\n")]
    format_errors = sum(e["kind"] == "format_error" for e in events)
    if not events:
        return {"status": "infrastructure_interruption", "rerun": True, "format_errors": format_errors}
    config = events[0]["data"]
    end = events[-1]
    if end["kind"] != "end":
        return {"status": "infrastructure_interruption", "rerun": True, "format_errors": format_errors}
    status = end["data"]["status"]
    if status != "complete":
        return dict(status=status, mechanism_recovery=False, rerun=False, format_errors=format_errors)
    records = [e["data"] for e in events if e["kind"] == "tool"]
    beliefs = {r["round"]: r["submission"]["hypothesis"] for r in records if r["submission"]}
    world = World(**config["world"])
    validate_strength(world, strength)
    try:
        metrics = score_hypothesis(beliefs[8], world, strength)
    except (ArithmeticError, ValueError, TypeError):
        return dict(status="invalid_code", mechanism_recovery=False, rerun=False, format_errors=format_errors)
    def family(h):
        try:
            return classify(h["radial_force"]).law
        except (ArithmeticError, ValueError):
            return "other"
    initial = family(beliefs[0])
    first = next((r["round"] for r in records if not r["submission"]
                  and rejects_canonical(experiments(r), config["sigma"])), None)
    revised = None
    if first is not None:
        # A latency is defined only for a canonical belief still held at the experiment.
        if family(beliefs[first-1]) in CANONICAL:
            revised = next((i for i in range(first, 9) if family(beliefs[i]) not in CANONICAL), None)
    return dict(status=status, format_errors=format_errors, **metrics, initial_preferred_law=initial, first_rejection=first,
                belief_revision_latency=None if revised is None else revised-first)


def pass3(successes, seeds):
    return math.comb(successes, 3) / math.comb(seeds, 3) if seeds >= 3 else None


def summarize_sessions(paths_and_strengths):
    """Aggregate one model, tag and setup. Each input is a (journal path, strength) pair."""
    rates = {name: [] for name in ("mechanism_recovery", "structural_recovery", "parameter_recovery",
                                    "canonical_attraction", "false_symmetry", "symmetry_identification",
                                    "hallucination", "incoherent", "extra_aligned", "python_consistent")}
    configurations = {}
    failures = {}
    seen = set()
    group = None
    interrupted = 0
    format_errors = 0
    for path, strength in paths_and_strengths:
        with Path(path).open() as file:
            config = json.loads(next(file))["data"]
        key = config["model"], config["tag"], config["setup"]
        if group is not None and key != group:
            raise ValueError("Summarize each model, tag and setup separately")
        group = key
        world = World(**config["world"])
        config_key = json.dumps(config["world"], sort_keys=True)
        identity = (config_key, config["seed"])
        if identity in seen:
            raise ValueError("Duplicate seed within a configuration")
        seen.add(identity)
        score = score_session(path, strength)
        format_errors += score["format_errors"]
        if score.get("rerun"):
            interrupted += 1
            continue
        configurations.setdefault(config_key, []).append(score["mechanism_recovery"])
        if score["status"] != "complete":
            status = score["status"]
            failures[status] = failures.get(status, 0) + 1
        for name, entries in rates.items():
            if name == "canonical_attraction" and world.canonical:
                continue
            if name == "false_symmetry" and world.eps == 0:
                continue
            # Recovery rates include counted failures. A claim based metric requires
            # an interpretable submission. Report its actual denominator explicitly.
            if name in score or name in ("structural_recovery", "parameter_recovery"):
                entries.append(bool(score.get(name, False)))
    consistency = [pass3(sum(outcomes), len(outcomes)) for outcomes in configurations.values()
                   if len(outcomes) >= 3]
    return dict(group=group, format_errors=format_errors, failures=failures, interrupted=interrupted,
                rates={k: dict(count=sum(v), denominator=len(v), rate=sum(v)/len(v) if v else None)
                       for k, v in rates.items()},
                pass3=float(np.mean(consistency)) if consistency else None,
                pass3_configurations=len(consistency))
