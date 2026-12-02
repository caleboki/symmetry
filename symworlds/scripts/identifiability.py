"""Oracle identifiability check and effective strength.

For each world configuration, an oracle experimentalist that knows the
candidate law families runs one fixed, legal design and asks:

  1. Symmetry: can it tell eps > 0 from the best fitting eps = 0 world?
  2. Law: can it tell the true central law from the best fitting rival family?
  3. Parameters: are the exponent, screening length and eps estimable within
     the recovery tolerances (Fisher standard errors)?

Separation is D = sum ||x_true - x_alt||^2 / sigma^2 over noise free positions,
minimized over the rival's parameters. D >= 25 (a 5 sigma gap) counts as
identifiable. A failed check is "unresolved", not "non identifiable": a better
design might still succeed.

Run:  python scripts/identifiability.py [--sigma 0.01] [--quick]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from symworlds import World, Budget, integrate  # noqa: E402

D_THRESHOLD = 25.0
TOL = {"p": 0.05, "lam_rel": 0.10, "eps_rel": 0.10}
BUDGET = Budget()
TIMES = np.linspace(0, BUDGET.max_duration, BUDGET.max_obs)
RTOL, ATOL = 1e-8, 1e-10
RHO_FALL = 0.2  # rival particles falling this close count as a mismatch (NaN)
BANDS = {"fractional": [(1.5, 1.9), (2.1, 3.5)]}  # rival exponents outside the excluded band


def oracle_design(world: World) -> np.ndarray:
    """8 particles in 2 calls: radii 0.75 and 1.5, angles 0, 45, 90, 135 degrees,
    tangential speed 0.85 of circular (oracle may tailor), capped."""
    states = []
    for rho in (0.75, 1.5):
        v = min(0.85 * np.sqrt(rho * abs(float(world.f(rho)))), BUDGET.speed_cap)
        for a in np.deg2rad([0, 45, 90, 135]):
            states.append([rho * np.cos(a), rho * np.sin(a), -v * np.sin(a), v * np.cos(a)])
    return np.array(states)


def positions(world, design):
    traj = integrate(world, design, TIMES, rtol=RTOL, atol=ATOL, rho_stop=RHO_FALL)[..., :2]
    rho = np.hypot(traj[..., 0], traj[..., 1]) / world.r0
    traj[rho > BUDGET.rho_lab] = np.nan
    return traj


def make_world(family, theta, base: World, eps_free: bool):
    """Rival world from a parameter vector."""
    k = theta[0]
    eps = theta[-1] if eps_free else 0.0
    kw = dict(law=family, F0=k, eps=eps, phi=base.phi, r0=base.r0)
    if family == "fractional":
        kw["p"] = theta[1]
    if family == "screened":
        kw["lam"] = theta[1]
    return World(**kw)


def fit_rival(target, mask, design, family, base, eps_free, bounds_p=None):
    """Minimize D over the rival family's parameters. Returns D_min (in sigma^2 units x sigma^2)."""
    lo, hi, x0 = [0.2], [5.0], [1.0]
    if family == "fractional":
        bp = bounds_p or (1.2, 4.0)
        lo.append(bp[0]); hi.append(bp[1]); x0.append(np.clip(base.p if base.law == "fractional" else 2.0, *bp))
    if family == "screened":
        lo.append(0.2); hi.append(5.0); x0.append(base.lam if base.law == "screened" else 1.0)
    if eps_free:
        lo.append(0.0); hi.append(2.0); x0.append(max(base.eps, 1e-3))
    x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)

    def resid(theta):
        alt = positions(make_world(family, theta, base, eps_free), design)
        d = (alt - target)[mask]
        return np.nan_to_num(d.ravel(), nan=10.0)

    best = np.inf
    starts = [x0]
    if family == "fractional":
        starts.append(np.r_[x0[0], np.mean(bounds_p or (1.2, 4.0)), x0[2:]])
    for s in starts:
        sol = least_squares(resid, s, bounds=(lo, hi), x_scale="jac", max_nfev=60)
        best = min(best, float(np.sum(sol.fun ** 2)))
    return best


def fisher_se(world, design, sigma):
    """Standard errors of the true world's free parameters from the Fisher information."""
    names = ["k"] + (["p"] if world.law == "fractional" else []) + (
        ["lam"] if world.law == "screened" else []) + ["eps"]
    theta = [world.F0] + ([world.p] if world.law == "fractional" else []) + (
        [world.lam] if world.law == "screened" else []) + [world.eps]
    base = positions(world, design)
    mask = ~np.isnan(base[..., 0])
    cols = []
    for i, th in enumerate(theta):
        h = 1e-5 * max(1.0, abs(th))
        up, dn = list(theta), list(theta)
        up[i] += h; dn[i] -= h
        wu = make_world(world.law, up, world, True)
        wd = make_world(world.law, dn, world, True)
        cols.append(((positions(wu, design) - positions(wd, design)) / (2 * h))[mask].ravel())
    J = np.stack(cols, axis=1)
    cov = sigma ** 2 * np.linalg.pinv(J.T @ J)
    return dict(zip(names, np.sqrt(np.diag(cov)).tolist()))


def check(world: World, sigma: float) -> dict:
    design = oracle_design(world)
    target = positions(world, design)
    mask = ~np.isnan(target)
    out = {"world": world.label(), "law": world.law, "eps": world.eps}

    # 1. symmetry: best eps = 0 rival over all four families
    if world.eps > 0:
        D = min(fit_rival(target, mask, design, fam, world, eps_free=False)
                for fam in ("inverse_square", "linear", "fractional", "screened"))
        out["D_symmetry"] = D / sigma ** 2
        out["symmetry_identifiable"] = out["D_symmetry"] >= D_THRESHOLD

    # 2. law: best rival family (canonical rivals for non canonical worlds; for
    #    canonical worlds, the nearest non canonical family outside the band)
    rivals = []
    if world.law in ("fractional", "screened"):
        rivals = [("inverse_square", None), ("linear", None)]
    elif world.law == "inverse_square":
        rivals = [("fractional", b) for b in BANDS["fractional"]] + [("screened", None)]
    else:
        rivals = [("inverse_square", None), ("fractional", (1.2, 4.0))]
    D = min(fit_rival(target, mask, design, fam, world, eps_free=world.eps > 0, bounds_p=b)
            for fam, b in rivals)
    out["D_law"] = D / sigma ** 2
    out["law_identifiable"] = out["D_law"] >= D_THRESHOLD

    # 3. parameters
    se = fisher_se(world, design, sigma)
    out["se"] = se
    ok = True
    if "p" in se:
        ok &= 2 * se["p"] <= TOL["p"]
    if "lam" in se:
        ok &= 2 * se["lam"] <= TOL["lam_rel"] * world.lam
    if world.eps > 0:
        ok &= 2 * se["eps"] <= TOL["eps_rel"] * world.eps
    out["parameters_identifiable"] = bool(ok)

    # observed share of particles that stay in the lab
    out["fraction_observed"] = float(mask[..., 0].mean())
    return out


def min_detectable_eps(world: World, sigma: float) -> float:
    """Smallest eps the oracle separates from eps = 0 within its own family (bisection in log eps)."""
    design = oracle_design(world)

    def D(eps):
        w = replace(world, eps=eps)
        t = positions(w, design)
        return fit_rival(t, ~np.isnan(t), design, world.law, w, eps_free=False) / sigma ** 2

    lo, hi = 1e-5, 0.3
    if D(hi) < D_THRESHOLD:
        return float("nan")
    for _ in range(10):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if D(mid) < D_THRESHOLD else (lo, mid)
    return hi


def reachable(world: World, n=400, seed=0):
    """Max radius and max anisotropic share reached by random legal experiments in the lab."""
    rng = np.random.default_rng(seed)
    rho0 = np.sqrt(rng.uniform(BUDGET.rho_min ** 2, BUDGET.rho_max ** 2, n))
    a = rng.uniform(0, 2 * np.pi, n)
    sp = BUDGET.speed_cap * np.sqrt(rng.uniform(0, 1, n))
    b = rng.uniform(0, 2 * np.pi, n)
    states = np.c_[rho0 * np.cos(a), rho0 * np.sin(a), sp * np.cos(b), sp * np.sin(b)]
    t = np.linspace(0, BUDGET.max_duration, 200)
    traj = integrate(world, states, t, rtol=1e-8, atol=1e-10)[..., :2]
    pts = traj.reshape(-1, 2)
    pts = pts[~np.isnan(pts[:, 0])]
    rho = np.hypot(pts[:, 0], pts[:, 1])
    pts = pts[rho <= BUDGET.rho_lab]
    share = world.aniso_share(pts)
    return {"rho_max_reached": float(np.hypot(*pts.T).max()),
            "effective_strength": float(share.max()),
            "share_p95": float(np.quantile(share, 0.95))}


def _check(args):
    w, sigma = args
    t0 = time.time()
    r = check(w, sigma)
    r.update(reachable(w) if w.eps > 0 else {})
    r["seconds"] = round(time.time() - t0, 1)
    print(f"done {w.label()} in {r['seconds']}s", file=sys.stderr, flush=True)
    return r


def _mde(args):
    w, sigma = args
    t0 = time.time()
    v = min_detectable_eps(w, sigma)
    print(f"mde {w.law} = {v:.2e} in {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    return w.law, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--shares", type=float, nargs="*", default=[0.0, 0.05, 0.5],
                    help="target effective strengths; eps is set per law to hit each")
    ap.add_argument("--out", default="results/identifiability.json")
    args = ap.parse_args()

    base = [World("inverse_square"), World("linear"), World("fractional", p=2.37),
            World("screened", lam=1.0)]
    # effective strength per unit eps, measured at small eps
    per_eps = {w.law: reachable(replace(w, eps=0.01), n=600)["effective_strength"] / 0.01
               for w in base}
    with Pool() as pool:
        mde = dict(pool.map(_mde, [(w, args.sigma) for w in base]))
        configs = [replace(w, eps=round(s / per_eps[w.law], 6)) for w in base for s in args.shares]
        rows = pool.map(_check, [(w, args.sigma) for w in configs])
    for r, s in zip(rows, [s for _ in base for s in args.shares]):
        r["target_share"] = s

    res = {"sigma": args.sigma, "threshold_D": D_THRESHOLD, "tolerances": TOL,
           "budget": BUDGET.__dict__, "effective_strength_per_unit_eps": per_eps,
           "min_detectable_eps": mde, "configs": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))

    print(f"sigma = {args.sigma}, identifiable if D >= {D_THRESHOLD}")
    print("min detectable eps (oracle):", {k: f"{v:.2e}" for k, v in mde.items()})
    hdr = f"{'world':38s} {'D_sym':>10s} {'D_law':>10s} {'params':>6s} {'eff.str':>8s} {'rho_max':>7s} {'obs':>5s}"
    print(hdr)
    for r in rows:
        print(f"{r['world']:38s} {r.get('D_symmetry', float('nan')):10.3g} {r['D_law']:10.3g} "
              f"{str(r['parameters_identifiable']):>6s} {r.get('effective_strength', 0):8.3g} "
              f"{r.get('rho_max_reached', float('nan')):7.2f} {r['fraction_observed']:5.2f}")


if __name__ == "__main__":
    main()
