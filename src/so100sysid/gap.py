"""Sim-to-real gap: how far, and how late, the simulation is from measured joint motion."""

import mujoco
import numpy as np

from so100sysid.model import ParamSet
from so100sysid.rollout import simulate
from so100sysid.types import Trajectory

_MAX_LAG_STEPS = 15  # 0.5 s at 30 Hz


def _lag_steps(sim_v: np.ndarray, real_v: np.ndarray) -> int:
    """Shift k >= 0 that best aligns real with sim delayed by k (real[t] ~ sim[t-k])."""
    if not np.any(sim_v) or not np.any(real_v):
        return 0
    best_k, best = 0, -np.inf
    for k in range(_MAX_LAG_STEPS + 1):
        a, b = sim_v[: len(sim_v) - k], real_v[k:]
        score = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        if score > best + 1e-12:
            best_k, best = k, score
    return best_k


def gap_report(
    model: mujoco.MjModel,
    params: ParamSet,
    trajs: list[Trajectory],
    rate_hz: float,
    delay_steps: int = 0,
) -> dict:
    sims = [simulate(model, params, tr.q[0], tr.ctrl, rate_hz, delay_steps) for tr in trajs]
    err = np.concatenate([s - tr.q for s, tr in zip(sims, trajs, strict=True)])
    sim_v = np.concatenate([np.diff(s, axis=0) for s in sims])
    real_v = np.concatenate([np.diff(tr.q, axis=0) for tr in trajs])
    lag = [1000.0 * _lag_steps(sim_v[:, j], real_v[:, j]) / rate_hz for j in range(err.shape[1])]
    rmse = np.sqrt(np.mean(err**2, axis=0))
    return {
        "rmse_rad": rmse.tolist(),
        "max_err_rad": np.abs(err).max(axis=0).tolist(),
        "lag_ms": lag,
        "mean_rmse_rad": float(rmse.mean()),
    }
