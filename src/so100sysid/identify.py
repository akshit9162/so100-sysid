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


@dataclass
class IdResult:
    params: ParamSet
    cost: float
    nfev: int
    history: list[float] = field(default_factory=list)  # cost at each accepted-or-trial point


def identify(
    model: mujoco.MjModel,
    trajs: list[Trajectory],
    init: ParamSet,
    rate_hz: float,
    delay_steps: int = 0,
    max_nfev: int = 200,
    workers: int | None = None,
) -> IdResult:
    span = np.diff(joint_ranges(model), axis=1).ravel()
    workers = workers or os.cpu_count() or 1
    models = [copy.deepcopy(model) for _ in range(workers)]  # MjModel is mutated per rollout
    free: queue.Queue[mujoco.MjModel] = queue.Queue()
    for m in models[1:] or models:
        free.put(m)
    history: list[float] = []

    def residual_on(m: mujoco.MjModel, x: np.ndarray) -> np.ndarray:
        p = ParamSet.from_log_vector(x)
        return np.concatenate(
            [((simulate(m, p, tr.q[0], tr.ctrl, rate_hz, delay_steps) - tr.q) / span).ravel() for tr in trajs]
        )

    x0 = init.to_log_vector()
    lb, ub = x0 - np.log(10), x0 + np.log(10)
    last: dict[str, np.ndarray] = {}

    def fun(x: np.ndarray) -> np.ndarray:
        r = residual_on(models[0], x)
        last["x"], last["r"] = x.copy(), r
        history.append(0.5 * float(r @ r))
        return r

    def jac(x: np.ndarray) -> np.ndarray:
        # Forward differences, one column per thread: MuJoCo releases the GIL while stepping.
        r0 = last["r"] if np.array_equal(last.get("x"), x) else residual_on(models[0], x)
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

    sol = least_squares(fun, x0, jac=jac, bounds=(lb, ub), max_nfev=max_nfev)
    return IdResult(ParamSet.from_log_vector(sol.x), float(sol.cost), int(sol.nfev), history)
