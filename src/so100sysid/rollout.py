"""Simulate position-servo tracking of a commanded joint trajectory."""

import mujoco
import numpy as np

from so100sysid.model import ARM_JOINTS, ParamSet, apply_params

_PARAM_ARRAYS = ("dof_damping", "dof_armature", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm")


def simulate(
    model: mujoco.MjModel,
    params: ParamSet,
    q0: np.ndarray,
    ctrl: np.ndarray,
    rate_hz: float,
    delay_steps: int = 0,
) -> np.ndarray:
    """Hold each ctrl row for one control period.

    Row k of the result is the arm qpos at the start of period k, before ctrl[k]
    acts (LeRobot's observation/action convention), so row 0 is q0.
    """
    substeps = 1.0 / (rate_hz * model.opt.timestep)
    if abs(substeps - round(substeps)) > 1e-9:
        raise ValueError(f"control period is {substeps:.3f} physics steps; must be an integer")
    substeps = int(round(substeps))
    if delay_steps:
        ctrl = np.vstack([np.repeat(ctrl[:1], delay_steps, 0), ctrl[:-delay_steps]])

    saved = {name: getattr(model, name).copy() for name in _PARAM_ARRAYS}
    apply_params(model, params)
    try:
        return _rollout(model, q0, ctrl, substeps)
    finally:
        for name, arr in saved.items():
            getattr(model, name)[:] = arr


def _rollout(model: mujoco.MjModel, q0: np.ndarray, ctrl: np.ndarray, substeps: int) -> np.ndarray:
    data = mujoco.MjData(model)
    qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
    acts = np.array([model.actuator(j).id for j in ARM_JOINTS])
    data.qpos[qadr] = q0
    data.ctrl[acts] = q0
    mujoco.mj_forward(model, data)

    out = np.empty_like(ctrl, dtype=float)
    for k, u in enumerate(ctrl):
        out[k] = data.qpos[qadr]
        data.ctrl[acts] = u
        mujoco.mj_step(model, data, nstep=substeps)
    return out
