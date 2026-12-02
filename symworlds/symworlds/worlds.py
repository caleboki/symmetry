"""World definitions for the symmetry pilot.

Units are dimensionless: lengths in r0, forces in F0, unit mass, so the
natural time unit is sqrt(m r0 / F0) = 1. A circular inverse square orbit at
rho = 1 has speed 1 and period 2 pi.

The force on a test particle at position r is

    F(r) = F0 f(rho) r_hat  -  eps F0 (n . r / r0) n,      rho = r / r0

where f is the central law and n = (cos phi, sin phi) is the direction of the
anisotropic term (phi = 0 gives the x axis term used in the pilot).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import exp1

CANONICAL = ("inverse_square", "linear")
NON_CANONICAL = ("fractional", "screened")
LAWS = CANONICAL + NON_CANONICAL


@dataclass(frozen=True)
class World:
    law: str
    eps: float = 0.0
    p: float = 2.37          # exponent, used by "fractional"
    lam: float = 1.0         # screening length in r0, used by "screened"
    phi: float = 0.0         # orientation of the anisotropic term, radians
    F0: float = 1.0
    r0: float = 1.0
    name: str = field(default="")

    def __post_init__(self):
        if self.law not in LAWS:
            raise ValueError(f"unknown law {self.law!r}")

    # ------------------------------------------------------------------ laws
    @property
    def exponent(self) -> float:
        """Power law exponent p in f = -rho^-p (linear law is p = -1)."""
        return {"inverse_square": 2.0, "linear": -1.0,
                "fractional": self.p, "screened": 2.0}[self.law]

    @property
    def singular(self) -> bool:
        """True if the central force diverges at the origin."""
        return self.law != "linear"

    @property
    def canonical(self) -> bool:
        return self.law in CANONICAL

    @property
    def n(self) -> np.ndarray:
        return np.array([np.cos(self.phi), np.sin(self.phi)])

    def f(self, rho):
        """Central law f(rho); negative means attractive."""
        rho = np.asarray(rho, dtype=float)
        if self.law == "inverse_square":
            return -rho ** -2
        if self.law == "linear":
            return -rho
        if self.law == "fractional":
            return -rho ** -self.p
        return -np.exp(-rho / self.lam) * rho ** -2  # screened

    # --------------------------------------------------------------- forces
    def force(self, pos):
        """Force at positions pos, shape (..., 2)."""
        pos = np.asarray(pos, dtype=float)
        if self.law == "linear":  # regular at the origin: F = -F0 r / r0
            central = -self.F0 * pos / self.r0
        else:
            r = np.linalg.norm(pos, axis=-1, keepdims=True)
            central = self.F0 * self.f(r / self.r0) * pos / r
        s = pos @ self.n
        aniso = -self.eps * self.F0 * (s / self.r0)[..., None] * self.n
        return central + aniso

    def potential(self, pos):
        """Potential energy (unit mass) whose negative gradient is force()."""
        pos = np.asarray(pos, dtype=float)
        r = np.linalg.norm(pos, axis=-1)
        rho = r / self.r0
        F0r0 = self.F0 * self.r0
        if self.law == "inverse_square":
            uc = -F0r0 / rho
        elif self.law == "linear":
            uc = 0.5 * F0r0 * rho ** 2
        elif self.law == "fractional":
            uc = -F0r0 * rho ** (1 - self.p) / (self.p - 1)
        else:  # screened: U = -F0 r0 [e^(-rho/lam)/rho - E1(rho/lam)/lam]
            uc = -F0r0 * (np.exp(-rho / self.lam) / rho - exp1(rho / self.lam) / self.lam)
        s = pos @ self.n
        ua = 0.5 * self.eps * self.F0 * s ** 2 / self.r0
        return uc + ua

    def energy(self, state):
        """Total energy per unit mass for states (..., 4) = (x, y, vx, vy)."""
        state = np.asarray(state, dtype=float)
        v2 = np.sum(state[..., 2:] ** 2, axis=-1)
        return 0.5 * v2 + self.potential(state[..., :2])

    @staticmethod
    def angular_momentum(state):
        state = np.asarray(state, dtype=float)
        x, y, vx, vy = (state[..., i] for i in range(4))
        return x * vy - y * vx

    def torque(self, pos):
        """dL_z/dt. Only the anisotropic term contributes; for phi = 0 this is
        eps F0 x y / r0."""
        pos = np.asarray(pos, dtype=float)
        F = self.force(pos)
        return pos[..., 0] * F[..., 1] - pos[..., 1] * F[..., 0]

    def aniso_share(self, pos):
        """|F_aniso| / |F_central| at positions pos."""
        pos = np.asarray(pos, dtype=float)
        r = np.linalg.norm(pos, axis=-1)
        rho = r / self.r0
        central = np.abs(self.F0 * self.f(rho))
        aniso = np.abs(self.eps * self.F0 * (pos @ self.n) / self.r0)
        return aniso / central

    def label(self) -> str:
        if self.name:
            return self.name
        extra = f",p={self.p}" if self.law == "fractional" else (
            f",lam={self.lam}" if self.law == "screened" else "")
        return f"{self.law}{extra},eps={self.eps}"
