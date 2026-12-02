import numpy as np
import pytest

from so100sysid.excite import multisine
from so100sysid.model import joint_ranges, load_model, nominal_params
from so100sysid.rollout import simulate

RATE = 30.0


def test_multisine_within_limits():
    model = load_model()
    u = multisine(model, duration_s=10.0, rate_hz=RATE, seed=0)
    lo, hi = joint_ranges(model).T
    span = hi - lo
    assert u.shape == (300, 5)
    assert np.all(u >= lo + 0.1 * span) and np.all(u <= hi - 0.1 * span)


def test_multisine_deterministic():
    model = load_model()
    a = multisine(model, 5.0, RATE, seed=3)
    b = multisine(model, 5.0, RATE, seed=3)
    assert np.array_equal(a, b)


def test_simulate_tracks_constant_ctrl():
    model = load_model()
    lo, hi = joint_ranges(model).T
    mid = (lo + hi) / 2
    ctrl = np.tile(mid, (int(3 * RATE), 1))
    q = simulate(model, nominal_params(model), q0=mid, ctrl=ctrl, rate_hz=RATE)
    assert q.shape == ctrl.shape
    assert np.all(np.abs(q[-1] - mid) < 0.05)


def test_simulate_rejects_bad_timestep():
    model = load_model()
    ctrl = np.zeros((10, 5))
    with pytest.raises(ValueError):
        simulate(model, nominal_params(model), np.zeros(5), ctrl, rate_hz=33.0)


def test_simulate_delay_shifts():
    model = load_model()
    p = nominal_params(model)
    u = multisine(model, 2.0, RATE, seed=1)
    q0 = u[0]
    delayed = simulate(model, p, q0, u, RATE, delay_steps=2)
    shifted = np.vstack([u[:1], u[:1], u[:-2]])
    assert np.allclose(delayed, simulate(model, p, q0, shifted, RATE))


def test_timestep_divides_30hz_control():
    model = load_model()
    substeps = 1 / (RATE * model.opt.timestep)
    assert abs(substeps - round(substeps)) < 1e-9
