"""SO-100 MuJoCo model and the per-joint parameters we identify."""

from dataclasses import dataclass, fields
from pathlib import Path

import mujoco
import numpy as np

MJCF = Path(__file__).resolve().parents[2] / "assets" / "trs_so_arm100" / "scene.xml"
ARM_JOINTS: tuple[str, ...] = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
_FLOOR = 1e-4  # log-space needs strictly positive values
_DAMPING_PRIOR = 0.1  # N·m·s/rad, used when the MJCF leaves joint damping at 0


@dataclass
class ParamSet:
    damping: np.ndarray
    armature: np.ndarray
    frictionloss: np.ndarray
    kp: np.ndarray

    def to_log_vector(self) -> np.ndarray:
        return np.log(np.concatenate([getattr(self, f.name) for f in fields(self)]))

    @classmethod
    def from_log_vector(cls, v: np.ndarray) -> "ParamSet":
        parts = np.split(np.exp(np.asarray(v, dtype=float)), len(fields(cls)))
        return cls(*parts)

    def copy(self) -> "ParamSet":
        return ParamSet(*(getattr(self, f.name).copy() for f in fields(self)))


CONTROL_HZ = 30.0  # LeRobot SO-100 datasets record at 30 fps
SUBSTEPS = 16


def load_model() -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    # 2 ms (the MJCF default) does not divide a 30 Hz control period; 1/480 s does.
    model.opt.timestep = 1.0 / (CONTROL_HZ * SUBSTEPS)
    # We identify free-space arm dynamics; floor/self contact would saturate the servos.
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return model


def joint_ranges(model: mujoco.MjModel) -> np.ndarray:
    """(5, 2) array of [lo, hi] radians for the arm joints."""
    return np.array([model.jnt_range[model.joint(j).id] for j in ARM_JOINTS])


def _dofs(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])


def _acts(model: mujoco.MjModel) -> np.ndarray:
    return np.array([model.actuator(j).id for j in ARM_JOINTS])


def nominal_params(model: mujoco.MjModel) -> ParamSet:
    dofs, acts = _dofs(model), _acts(model)
    return ParamSet(
        damping=np.where(model.dof_damping[dofs] > 0, model.dof_damping[dofs], _DAMPING_PRIOR),
        armature=np.maximum(model.dof_armature[dofs].copy(), _FLOOR),
        frictionloss=np.maximum(model.dof_frictionloss[dofs].copy(), _FLOOR),
        kp=model.actuator_gainprm[acts, 0].copy(),
    )


def apply_params(model: mujoco.MjModel, p: ParamSet) -> None:
    """Write p into model. The servo's velocity gain (biasprm[2]) stays as compiled."""
    dofs, acts = _dofs(model), _acts(model)
    model.dof_damping[dofs] = p.damping
    model.dof_armature[dofs] = p.armature
    model.dof_frictionloss[dofs] = p.frictionloss
    model.actuator_gainprm[acts, 0] = p.kp
    model.actuator_biasprm[acts, 1] = -p.kp
