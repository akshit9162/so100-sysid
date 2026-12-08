import numpy as np
import pytest

from so100sysid.excite import multisine
from so100sysid.identify import identify
from so100sysid.model import ParamSet, load_model, nominal_params
from so100sysid.plant import SyntheticPlant

pytest.importorskip("mujoco.mjx")
from so100sysid.mjx_jac import MjxResidual  # noqa: E402

RATE = 30.0


@pytest.fixture(scope="module")
def problem():
    model = load_model()
    nominal = nominal_params(model)
    truth = nominal.copy()
    truth.kp = truth.kp * 0.7
    plant = SyntheticPlant(model, truth, noise_std=0.0, delay_steps=1, seed=0)
    # Unequal lengths exercise the padding mask.
    trajs = [plant.record(multisine(model, d, RATE, seed=s), RATE) for s, d in ((0, 1.0), (1, 1.5))]
    return model, nominal, trajs


def test_residual_matches_c_rollout(problem):
    model, nominal, trajs = problem
    res = MjxResidual(model, trajs, RATE, delay_steps=1, fit_offsets=True)
    x = np.concatenate([nominal.to_log_vector(), np.full(5, 0.01)])
    r_c = res.reference_residual(x)
    np.testing.assert_allclose(res.residual(x), r_c, atol=1e-10)


def test_jacobian_matches_finite_differences(problem):
    model, nominal, trajs = problem
    res = MjxResidual(model, trajs, RATE, delay_steps=1, fit_offsets=False)
    x = nominal.to_log_vector()
    J = res.jacobian(x)
    h = 1e-6
    for i in (0, 10, 15, 19):  # damping, frictionloss, kp columns
        e = np.zeros_like(x)
        e[i] = h
        fd = (res.reference_residual(x + e) - res.reference_residual(x - e)) / (2 * h)
        np.testing.assert_allclose(J[:, i], fd, rtol=1e-3, atol=1e-7)


def test_identify_with_exact_jacobian_recovers_kp(problem):
    model, nominal, trajs = problem
    out = identify(model, trajs, nominal, RATE, delay_steps=1, max_nfev=30, jac="mjx")
    assert out.cost < 1e-3 * out.history[0]
    np.testing.assert_allclose(out.params.kp, nominal.kp * 0.7, rtol=0.05)


def test_unknown_jacobian_mode_is_rejected(problem):
    model, nominal, trajs = problem
    with pytest.raises(ValueError, match="jac"):
        identify(model, trajs, nominal, RATE, jac="bogus")


def test_paramset_roundtrip_unchanged():
    p = nominal_params(load_model())
    np.testing.assert_allclose(ParamSet.from_log_vector(p.to_log_vector()).kp, p.kp)
