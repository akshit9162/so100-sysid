import numpy as np

from so100sysid.model import ARM_JOINTS, ParamSet, apply_params, joint_ranges, load_model, nominal_params


def test_arm_joints_count():
    assert len(ARM_JOINTS) == 5


def test_log_vector_roundtrip():
    p = ParamSet(
        damping=np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        armature=np.full(5, 0.1),
        frictionloss=np.full(5, 0.05),
        kp=np.full(5, 50.0),
    )
    q = ParamSet.from_log_vector(p.to_log_vector())
    for field in ("damping", "armature", "frictionloss", "kp"):
        assert np.allclose(getattr(p, field), getattr(q, field))


def test_apply_params_writes_model():
    model = load_model()
    p = nominal_params(model)
    p.kp = np.full(5, 7.0)
    p.damping = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    apply_params(model, p)
    for i, name in enumerate(ARM_JOINTS):
        act = model.actuator(name).id
        dof = model.jnt_dofadr[model.joint(name).id]
        assert model.actuator_gainprm[act, 0] == 7.0
        assert model.actuator_biasprm[act, 1] == -7.0
        assert model.dof_damping[dof] == p.damping[i]


def test_nominal_damping_prior_when_mjcf_has_none():
    # MJCF sets no joint damping; identification needs a realistic starting guess.
    assert np.allclose(nominal_params(load_model()).damping, 0.1)


def test_joint_ranges_shape_and_order():
    r = joint_ranges(load_model())
    assert r.shape == (5, 2) and np.all(r[:, 0] < r[:, 1])
    assert np.allclose(r[0], [-1.92, 1.92])  # Rotation


def test_contacts_disabled_for_free_space_identification():
    import mujoco

    assert load_model().opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CONTACT
