import numpy as np
import pytest

from symworlds import (World, integrate, Lab, Budget, BudgetError, asf_test, rotation,
                       reflection, transform, residual)

LAW_KW = [dict(law="inverse_square"), dict(law="linear"),
          dict(law="fractional", p=2.37), dict(law="screened", lam=1.0)]
IDS = ["inverse_square", "linear", "fractional", "screened"]

# a bound, slightly eccentric orbit start for each law (tangential speed below circular)
def start(world, rho=1.0, frac=0.9, angle=0.3):
    v_circ = np.sqrt(rho * abs(world.f(rho)))
    pos = rho * np.array([np.cos(angle), np.sin(angle)])
    vel = frac * v_circ * np.array([-np.sin(angle), np.cos(angle)])
    return np.concatenate([pos, vel])


T = np.linspace(0, 10, 2001)


@pytest.mark.parametrize("kw", LAW_KW, ids=IDS)
def test_force_is_minus_gradient_of_potential(kw):
    w = World(eps=0.3, phi=0.4, **kw)
    rng = np.random.default_rng(1)
    pts = rng.uniform(0.6, 1.9, (20, 1)) * np.c_[np.cos(a := rng.uniform(0, 6.28, 20)), np.sin(a)]
    h = 1e-6
    grad = np.stack([(w.potential(pts + h * e) - w.potential(pts - h * e)) / (2 * h)
                     for e in np.eye(2)], axis=-1)
    assert np.allclose(w.force(pts), -grad, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("eps", [0.0, 0.3])
@pytest.mark.parametrize("kw", LAW_KW, ids=IDS)
def test_energy_conserved(kw, eps):
    w = World(eps=eps, **kw)
    traj = integrate(w, [start(w)], T)[0]
    E = w.energy(traj)
    # scale by the energy actually exchanged (kinetic), since total E can sit near zero
    scale = np.mean(0.5 * np.sum(traj[:, 2:] ** 2, axis=1))
    assert np.max(np.abs(E - E[0])) / scale < 1e-7


@pytest.mark.parametrize("kw", LAW_KW, ids=IDS)
def test_angular_momentum_conserved_when_symmetric(kw):
    w = World(eps=0.0, **kw)
    traj = integrate(w, [start(w)], T)[0]
    L = w.angular_momentum(traj)
    assert np.max(np.abs(L - L[0])) < 1e-8


@pytest.mark.parametrize("kw", LAW_KW, ids=IDS)
def test_torque_formula(kw):
    """dL/dt = eps F0 x y / r0 along a real trajectory."""
    w = World(eps=0.3, **kw)
    traj = integrate(w, [start(w)], T)[0]
    L = w.angular_momentum(traj)
    dLdt = np.gradient(L, T)
    x, y = traj[:, 0], traj[:, 1]
    predicted = w.eps * w.F0 * x * y / w.r0
    inner = slice(5, -5)
    assert np.allclose(dLdt[inner], predicted[inner], atol=2e-4 * np.max(np.abs(predicted)) + 1e-6)
    assert np.allclose(w.torque(traj[:, :2]), predicted)


def apsidal_angles(world, frac=0.8):
    t = np.linspace(0, 60, 60001)
    traj = integrate(world, [start(world, frac=frac, angle=0.0)], t)[0]
    r = np.hypot(traj[:, 0], traj[:, 1])
    idx = np.where((r[1:-1] < r[:-2]) & (r[1:-1] < r[2:]))[0] + 1
    ang = np.unwrap(np.arctan2(traj[:, 1], traj[:, 0]))
    # parabolic refinement of each minimum between grid points
    a, b, c = r[idx - 1], r[idx], r[idx + 1]
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    peri = ang[idx] + delta * 0.5 * (ang[idx + 1] - ang[idx - 1])
    return np.diff(peri)


def test_bertrand_inverse_square_closes():
    d = apsidal_angles(World("inverse_square"))
    assert np.allclose(d, 2 * np.pi, atol=1e-3)


def test_bertrand_linear_closes():
    # centred ellipse: periapsis twice per revolution, half a turn apart
    d = apsidal_angles(World("linear"))
    assert np.allclose(d, np.pi, atol=1e-3)


@pytest.mark.parametrize("kw", [dict(law="fractional", p=2.37), dict(law="screened", lam=1.0)],
                         ids=["fractional", "screened"])
def test_non_canonical_orbits_precess(kw):
    d = apsidal_angles(World(**kw))
    assert np.all(np.abs(d - 2 * np.pi) > 0.05)


@pytest.mark.parametrize("kw", LAW_KW, ids=IDS)
def test_rotation_symmetry_only_at_eps_zero(kw):
    t = np.linspace(0, 10, 50)
    g = rotation(np.pi / 2)
    s0 = np.array([start(World(**kw))])
    for eps, holds in [(0.0, True), (0.3, False)]:
        w = World(eps=eps, **kw)
        a = integrate(w, transform(g, s0), t)
        b = integrate(w, s0, t)
        R = residual(a, b, g)[0]
        assert (R < 1e-6) if holds else (R > 1e-2), (eps, R)


@pytest.mark.parametrize("kw", LAW_KW, ids=IDS)
def test_reflections_hold_at_any_eps(kw):
    t = np.linspace(0, 10, 50)
    w = World(eps=0.3, **kw)
    s0 = np.array([start(w)])
    for axis in (0.0, np.pi / 2):  # across the x axis and across the y axis
        g = reflection(axis)
        R = residual(integrate(w, transform(g, s0), t), integrate(w, s0, t), g)[0]
        assert R < 1e-6


def test_linear_law_share_is_constant():
    w = World("linear", eps=0.2)
    pts = np.array([[0.5, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    assert np.allclose(w.aniso_share(pts), 0.2)


def test_power_law_share_formula():
    w = World("fractional", p=2.37, eps=0.1)
    rho, th = 1.7, 0.4
    pt = rho * np.array([[np.cos(th), np.sin(th)]])
    assert np.isclose(w.aniso_share(pt)[0], 0.1 * rho ** 3.37 * abs(np.cos(th)))


def test_lab_enforces_budget_and_region():
    lab = Lab(World("inverse_square"), budget=Budget(max_calls=2))
    ok = [[1.0, 0.0, 0.0, 1.0]]
    t = np.linspace(0, 5, 10)
    with pytest.raises(BudgetError):
        lab.observe([[0.3, 0.0, 0.0, 1.0]], t)        # too close to the source
    with pytest.raises(BudgetError):
        lab.observe([[1.0, 0.0, 0.0, 2.0]], t)        # too fast
    with pytest.raises(BudgetError):
        lab.observe(ok, np.linspace(0, 20, 10))       # too long
    with pytest.raises(BudgetError):
        lab.observe(ok * 6, t)                        # too many particles
    lab.observe(ok, t)
    with pytest.raises(BudgetError):
        asf_test(lab, ok, t, "rotation", 1.0)         # needs 2 calls, only 1 left


def test_particles_leaving_the_lab_are_not_observed():
    lab = Lab(World("inverse_square"), seed=1)
    t = np.linspace(0, 10, 50)
    obs = lab.observe([[2.0, 0.0, 0.0, 1.2]], t)[0]   # above escape speed at rho = 2
    rho = np.hypot(obs[:, 0], obs[:, 1])
    assert np.isnan(obs[-1, 0]) and np.nanmax(rho) < 3.0 + 0.1


def test_noise_level():
    lab = Lab(World("inverse_square"), sigma=0.02, seed=3)
    t = np.linspace(0, 5, 50)
    s0 = [[1.0, 0.0, 0.0, 1.0]] * 5
    noisy = lab.observe(s0, t)
    clean = integrate(lab.world, s0, t)
    assert abs(np.std(noisy - clean) - 0.02) < 0.002


def test_asf_separates_symmetric_from_broken():
    t = np.linspace(0, 10, 50)
    s0 = [[1.5, 0.0, 0.0, 0.7]]
    out = {}
    for eps in (0.0, 0.3):
        lab = Lab(World("inverse_square", eps=eps), sigma=0.01, seed=5)
        r = asf_test(lab, s0, t, "rotation", np.pi / 2)
        out[eps] = r["residual"][0] / r["noise_floor"][0]
    assert out[0.0] < 2.0 and out[0.3] > 10.0


def test_linear_law_passes_through_the_origin():
    w = World("linear", eps=0.5)
    t = np.linspace(0, 10, 200)
    traj = integrate(w, [[1.0, 0.0, -1.0, 0.0]], t)[0]   # aimed straight at the source
    assert not np.any(np.isnan(traj))
    E = w.energy(traj)
    assert np.max(np.abs(E - E[0])) < 1e-9
