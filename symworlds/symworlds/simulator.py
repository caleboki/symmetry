"""Integrator, measurement noise and the budgeted experiment interface.

Test particles do not interact, so each one moves independently in the fixed
field of the source. The agent sees noisy positions and velocities at the
times it requests, subject to a session budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .worlds import World

RHO_MIN_SAFE = 0.05  # integration stops if a particle falls this close to the source


def integrate(world: World, states0, times, rtol=1e-10, atol=1e-12, rho_stop=RHO_MIN_SAFE):
    """Noise free trajectories.

    states0: (N, 4) initial (x, y, vx, vy); times: increasing array, times[0] >= 0.
    Returns (N, T, 4). Rows after a particle hits the source are NaN.
    """
    states0 = np.atleast_2d(np.asarray(states0, dtype=float))
    times = np.asarray(times, dtype=float)
    out = np.full((len(states0), len(times), 4), np.nan)

    if len(times) == 1 and times[0] == 0:
        return states0[:, None, :].copy()

    def rhs(t, y):
        return np.concatenate([y[2:], world.force(y[:2])])

    def hit_source(t, y):
        return np.hypot(y[0], y[1]) / world.r0 - rho_stop
    hit_source.terminal = True

    for i, s0 in enumerate(states0):
        sol = solve_ivp(rhs, (0.0, times[-1]), s0, method="DOP853", t_eval=times,
                        rtol=rtol, atol=atol, events=hit_source if world.singular else None)
        if np.size(sol.y):
            out[i, : sol.y.shape[1]] = sol.y.T
    return out


@dataclass
class Budget:
    """Per session limits, identical for every agent setup."""
    max_calls: int = 16              # simulator calls per session (an ASF test costs 2)
    max_particles: int = 5           # particles per call
    max_obs: int = 50                # observation times per call
    max_duration: float = 10.0       # longest time any call may run, in natural units
    rho_min: float = 0.5             # allowed starting radius
    rho_max: float = 2.0
    speed_cap: float = 1.2           # maximum starting speed
    rho_lab: float = 3.0             # detector radius: particles beyond it are not observed


class BudgetError(ValueError):
    pass


@dataclass
class Lab:
    """What an agent interacts with: one world, one budget, noisy observations."""
    world: World
    sigma: float = 0.01              # noise on positions (in r0) and velocities
    budget: Budget = field(default_factory=Budget)
    seed: int = 0
    calls_used: int = 0
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def validate(self, states0, times, calls=1):
        b = self.budget
        states0 = np.atleast_2d(np.asarray(states0, dtype=float))
        times = np.asarray(times, dtype=float)
        if self.calls_used + calls > b.max_calls:
            raise BudgetError(f"budget exhausted: {self.calls_used} of {b.max_calls} calls used")
        if len(states0) > b.max_particles:
            raise BudgetError(f"at most {b.max_particles} particles per call")
        if len(times) > b.max_obs:
            raise BudgetError(f"at most {b.max_obs} observation times per call")
        if times.min() < 0 or times.max() > b.max_duration or np.any(np.diff(times) <= 0):
            raise BudgetError(f"times must increase within [0, {b.max_duration}]")
        rho = np.hypot(states0[:, 0], states0[:, 1]) / self.world.r0
        # Orthogonal transformations can move a legal boundary point by a few ulps.
        slack = 4 * np.finfo(float).eps
        if np.any(rho < b.rho_min * (1 - slack)) or np.any(rho > b.rho_max * (1 + slack)):
            raise BudgetError(f"starting radius must lie in [{b.rho_min}, {b.rho_max}] r0")
        if np.any(np.hypot(states0[:, 2], states0[:, 3]) > b.speed_cap * (1 + slack)):
            raise BudgetError(f"starting speed must be at most {b.speed_cap}")
        return states0, times

    def observe(self, states0, times):
        """Run one experiment: noisy (N, T, 4) observations. Costs one call."""
        states0, times = self.validate(states0, times)
        self.calls_used += 1
        clean = integrate(self.world, states0, times)
        noisy = clean + self.rng.normal(0.0, self.sigma, clean.shape)
        outside = np.hypot(clean[..., 0], clean[..., 1]) / self.world.r0 > self.budget.rho_lab
        noisy[outside] = np.nan  # left the detector region (stays NaN, as in the clean run)
        self.log.append({"kind": "observe", "states0": states0.tolist(), "times": times.tolist()})
        return noisy
