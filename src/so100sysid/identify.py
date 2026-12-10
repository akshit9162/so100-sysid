"""Fit per-joint dynamics parameters by least squares on joint-position error."""

import copy
import os
import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.optimize import least_squares

from so100sysid.model import ParamSet, joint_ranges
from so100sysid.rollout import simulate
from so100sysid.types import Trajectory

_FD_STEP = np.sqrt(np.finfo(float).eps)  # same relative step as scipy's "2-point"


def c_residual(
    m: mujoco.MjModel,
    trajs: list[Trajectory],
    x: np.ndarray,
    n_log: int,
    rate_hz: float,
    delay_steps: int,
    fit_offsets: bool,
    span: np.ndarray,
) -> np.ndarray:
    """Joint-position error / joint range for every sample, with q_model = q_log + offset."""
    p = ParamSet.from_log_vector(x[:n_log])
    off = x[n_log:] if fit_offsets else 0.0
    return np.concatenate(
        [
            ((simulate(m, p, tr.q[0] + off, tr.ctrl + off, rate_hz, delay_steps) - off - tr.q) / span).ravel()
            for tr in trajs
        ]
    )


@dataclass
class IdResult:
    params: ParamSet
    cost: float
    nfev: int
    history: list[float] = field(default_factory=list)  # cost at each accepted-or-trial point
    offsets_rad: np.ndarray | None = None  # q_model = q_log + offset, when fitted


def identify(
    model: mujoco.MjModel,
    trajs: list[Trajectory],
    init: ParamSet,
    rate_hz: float,
    delay_steps: int = 0,
    max_nfev: int = 200,
    workers: int | None = None,
    fit_offsets: bool = False,
    jac: str = "fd",  # "fd": parallel forward differences in C MuJoCo; "mjx": exact, by autodiff through MJX
) -> IdResult:
    if jac not in ("fd", "mjx"):
        raise ValueError(f"jac must be 'fd' or 'mjx', got {jac!r}")
    span = np.diff(joint_ranges(model), axis=1).ravel()
    workers = workers or os.cpu_count() or 1
    models = [copy.deepcopy(model) for _ in range(workers)]  # MjModel is mutated per rollout
    free: queue.Queue[mujoco.MjModel] = queue.Queue()
    for m in models[1:] or models:
        free.put(m)
    history: list[float] = []

    n_log = init.to_log_vector().size

    def residual_on(m: mujoco.MjModel, x: np.ndarray) -> np.ndarray:
        return c_residual(m, trajs, x, n_log, rate_hz, delay_steps, fit_offsets, span)

    x0 = init.to_log_vector()
    lb, ub = x0 - np.log(10), x0 + np.log(10)
    if fit_offsets:
        x0, lb, ub = (np.concatenate([v, np.full(5, c)]) for v, c in ((x0, 0.0), (lb, -np.pi), (ub, np.pi)))
    last: dict[str, np.ndarray] = {}

    def fun(x: np.ndarray) -> np.ndarray:
        r = residual_on(models[0], x)
        last["x"], last["r"] = x.copy(), r
        history.append(0.5 * float(r @ r))
        return r

    def fd_jac(x: np.ndarray) -> np.ndarray:
        # Forward differences, one column per thread: MuJoCo releases the GIL while stepping.
        r0 = last["r"] if "x" in last and np.array_equal(last["x"], x) else residual_on(models[0], x)
        h = _FD_STEP * np.maximum(1.0, np.abs(x))
        h = np.where(x + h > ub, -h, h)

        def column(i: int) -> np.ndarray:
            xi = x.copy()
            xi[i] += h[i]
            m = free.get()  # a model no other thread is using
            try:
                return (residual_on(m, xi) - r0) / h[i]
            finally:
                free.put(m)

        with ThreadPoolExecutor(workers) as pool:
            return np.column_stack(list(pool.map(column, range(x.size))))

    if jac == "mjx":
        from so100sysid.mjx_jac import MjxResidual  # JAX is only loaded when asked for

        jac_fn = MjxResidual(model, trajs, rate_hz, delay_steps, fit_offsets).jacobian
    else:
        jac_fn = fd_jac
    sol = least_squares(fun, x0, jac=jac_fn, bounds=(lb, ub), max_nfev=max_nfev)
    return IdResult(
        ParamSet.from_log_vector(sol.x[:n_log]),
        float(sol.cost),
        int(sol.nfev),
        history,
        sol.x[n_log:].copy() if fit_offsets else None,
    )
