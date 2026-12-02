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


def test_simulate_leaves_model_params_unchanged():
    model = load_model()
    before = nominal_params(model)
    p = before.copy()
    p.kp = p.kp * 0.5
    p.damping = p.damping * 3
    simulate(model, p, np.zeros(5), np.zeros((5, 5)), RATE)
    after = nominal_params(model)
    assert np.allclose(after.kp, before.kp) and np.allclose(after.damping, before.damping)
    assert np.all(model.dof_damping == 0)  # raw MJCF value restored, not the prior


def test_default_excitation_does_not_saturate_servos():
    # Saturated servos hide kp/damping from the fit (found while building Task 3).
    import mujoco

    from so100sysid.model import ARM_JOINTS, apply_params

    model = load_model()
    apply_params(model, nominal_params(model))
    acts = [model.actuator(j).id for j in ARM_JOINTS]
    qadr = [model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS]
    limit = model.actuator_forcerange[acts, 1]
    for seed in range(3):
        u = multisine(model, 8.0, RATE, seed=seed)
        data = mujoco.MjData(model)
        data.qpos[qadr] = u[0]
        for row in u:
            data.ctrl[acts] = row
            for _ in range(16):
                mujoco.mj_step(model, data)
                assert np.all(np.abs(data.actuator_force[acts]) < 0.99 * limit)


def test_simulate_row_k_is_state_before_ctrl_k():
    # LeRobot convention: observation.state[k] is measured before action[k] is applied.
    model = load_model()
    u = multisine(model, 1.0, RATE, seed=0)
    q0 = u[0] + 0.05
    q = simulate(model, nominal_params(model), q0, u, RATE)
    assert np.allclose(q[0], q0)
    assert np.allclose(q[1], simulate(model, nominal_params(model), q0, u[:2], RATE)[1])
