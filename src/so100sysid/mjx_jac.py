"""Exact residual Jacobians by differentiating through MJX (MuJoCo in JAX).

The C rollout in `rollout.py` stays the source of truth for the residual; MJX reproduces it to
float64 round-off and adds forward-mode derivatives with respect to the log-parameters (and the
calibration offsets). Trajectories of different lengths are padded to one length and masked, so
the whole set compiles once.
"""

import copy

import jax

jax.config.update("jax_enable_x64", True)  # the C rollout is float64; float32 drifts over 10^4 steps

import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from mujoco import mjx  # noqa: E402

from so100sysid.model import ARM_JOINTS, _acts, _dofs, joint_ranges  # noqa: E402
from so100sysid.types import Trajectory  # noqa: E402

N_JOINTS = len(ARM_JOINTS)


def delayed(ctrl: np.ndarray, delay_steps: int) -> np.ndarray:
    """Same shift as rollout.simulate: hold the first command for `delay_steps` periods."""
    if not delay_steps:
        return ctrl
    return np.vstack([np.repeat(ctrl[:1], delay_steps, 0), ctrl[:-delay_steps]])


class MjxResidual:
    def __init__(
        self,
        model: mujoco.MjModel,
        trajs: list[Trajectory],
        rate_hz: float,
        delay_steps: int = 0,
        fit_offsets: bool = False,
    ):
        self.model, self.trajs, self.rate_hz = model, trajs, rate_hz
        self.delay_steps, self.fit_offsets = delay_steps, fit_offsets
        self.n_log = 4 * N_JOINTS
        self.span = np.diff(joint_ranges(model), axis=1).ravel()
        substeps = 1.0 / (rate_hz * model.opt.timestep)
        if abs(substeps - round(substeps)) > 1e-9:
            raise ValueError(f"control period is {substeps:.3f} physics steps; must be an integer")

        m = copy.deepcopy(model)  # the C model stays untouched
        # No contacts here, and MJX's elliptic-cone path fails to trace with zero contacts
        # (it indexes with an empty float array). With contacts disabled the cone type changes nothing.
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        mx = mjx.put_model(m)
        dofs, acts = jnp.array(_dofs(model)), jnp.array(_acts(model))
        qadr = jnp.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])

        T = max(len(tr.q) for tr in trajs)
        pad = lambda a: np.vstack([a, np.repeat(a[-1:], T - len(a), 0)])  # noqa: E731
        ctrl = np.stack([pad(delayed(tr.ctrl, delay_steps)) for tr in trajs])
        q = np.stack([pad(tr.q) for tr in trajs])
        q0 = np.stack([tr.q[0] for tr in trajs])
        # Flat indices of the real (unpadded) entries, in the C residual's order: traj, time, joint.
        valid = np.concatenate(
            [(i * T + np.arange(len(tr.q)))[:, None] * N_JOINTS + np.arange(N_JOINTS) for i, tr in enumerate(trajs)]
        ).ravel()
        n_sub, span = int(round(substeps)), jnp.array(self.span)

        def rollout(mm_, q0_, u):
            d = mjx.make_data(mm_)
            d = d.replace(qpos=d.qpos.at[qadr].set(q0_), ctrl=d.ctrl.at[acts].set(q0_))
            d = mjx.forward(mm_, d)

            @jax.checkpoint  # keep memory flat over thousands of physics steps
            def period(d, uk):
                qk = d.qpos[qadr]
                d = d.replace(ctrl=d.ctrl.at[acts].set(uk))
                return jax.lax.fori_loop(0, n_sub, lambda _, d: mjx.step(mm_, d), d), qk

            return jax.lax.scan(period, d, u)[1]

        def residual(x):
            damping, armature, friction, kp = jnp.split(jnp.exp(x[: self.n_log]), 4)
            off = x[self.n_log :] if fit_offsets else jnp.zeros(N_JOINTS)
            mm_ = mx.replace(
                dof_damping=mx.dof_damping.at[dofs].set(damping),
                dof_armature=mx.dof_armature.at[dofs].set(armature),
                dof_frictionloss=mx.dof_frictionloss.at[dofs].set(friction),
                actuator_gainprm=mx.actuator_gainprm.at[acts, 0].set(kp),
                actuator_biasprm=mx.actuator_biasprm.at[acts, 1].set(-kp),
            )
            sim = jax.vmap(rollout, in_axes=(None, 0, 0))(mm_, jnp.array(q0) + off, jnp.array(ctrl) + off)
            r = (sim - off - jnp.array(q)) / span
            return jnp.take(r.ravel(), jnp.array(valid))

        self._residual = jax.jit(residual)
        self._jacobian = jax.jit(jax.jacfwd(residual))

    def residual(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._residual(jnp.asarray(x)))

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._jacobian(jnp.asarray(x)))

    def reference_residual(self, x: np.ndarray) -> np.ndarray:
        """The C-MuJoCo residual that `identify` minimises, for checking this one against."""
        from so100sysid.identify import c_residual

        return c_residual(
            self.model, self.trajs, x, self.n_log, self.rate_hz, self.delay_steps, self.fit_offsets, self.span
        )
