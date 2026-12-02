"""Active Symmetry Falsification (ASF).

Tests whether the unknown flow map commutes with a transformation g:

    Phi_t(g x0)  =?  g Phi_t(x0)

by running the original and the transformed experiment and comparing them.
The tool reports evidence (raw observations, residual, noise floor); it never
says whether the symmetry holds.
"""
from __future__ import annotations

import numpy as np

from .simulator import Lab

ETA = 1e-9


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def reflection(axis_angle: float) -> np.ndarray:
    """Reflection across the line through the origin at axis_angle."""
    c, s = np.cos(2 * axis_angle), np.sin(2 * axis_angle)
    return np.array([[c, s], [s, -c]])


def transform(matrix: np.ndarray, states) -> np.ndarray:
    """Apply a 2x2 linear map to positions and velocities alike."""
    states = np.asarray(states, dtype=float)
    out = np.empty_like(states)
    out[..., :2] = states[..., :2] @ matrix.T
    out[..., 2:] = states[..., 2:] @ matrix.T
    return out


def residual(obs_transformed_first, obs_original, matrix) -> np.ndarray:
    """R_g per particle: relative RMS mismatch between the two routes, on positions."""
    a = obs_transformed_first[..., :2]
    b = transform(matrix, obs_original)[..., :2]
    num = np.nansum(np.sum((a - b) ** 2, axis=-1), axis=-1)
    den = np.nansum(np.sum(obs_original[..., :2] ** 2, axis=-1), axis=-1) + ETA
    return np.sqrt(num / den)


def noise_floor(obs_original, sigma: float) -> np.ndarray:
    """Expected R_g from noise alone in a symmetric world.

    Each route carries independent noise of size sigma per coordinate, so the
    difference has variance 2 sigma^2 per coordinate, 4 sigma^2 per 2D point.
    """
    T = np.sum(~np.isnan(obs_original[..., 0]), axis=-1)
    den = np.nansum(np.sum(obs_original[..., :2] ** 2, axis=-1), axis=-1) + ETA
    return np.sqrt(4 * sigma ** 2 * T / den)


def asf_test(lab: Lab, states0, times, kind: str, angle: float) -> dict:
    """Run one ASF test. kind is 'rotation' or 'reflection'; costs two calls."""
    matrix = rotation(angle) if kind == "rotation" else reflection(angle)
    states0, times = lab.validate(states0, times, calls=2)
    original = lab.observe(states0, times)
    transformed = lab.observe(transform(matrix, states0), times)
    return {
        "kind": kind,
        "angle": angle,
        "observations_original": original,
        "observations_transformed": transformed,
        "residual": residual(transformed, original, matrix),
        "noise_floor": noise_floor(original, lab.sigma),
    }
