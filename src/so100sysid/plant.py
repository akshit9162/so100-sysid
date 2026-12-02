"""A stand-in 'real' arm: the same model with hidden parameters, sensor noise and latency."""

import mujoco
import numpy as np

from so100sysid.model import ParamSet
from so100sysid.rollout import simulate
from so100sysid.types import Trajectory


class SyntheticPlant:
    def __init__(
        self,
        model: mujoco.MjModel,
        true_params: ParamSet,
        noise_std: float = 0.002,
        delay_steps: int = 1,
        seed: int = 0,
    ):
        self.model, self.true_params = model, true_params
        self.noise_std, self.delay_steps = noise_std, delay_steps
        self.rng = np.random.default_rng(seed)

    def record(self, ctrl: np.ndarray, rate_hz: float) -> Trajectory:
        q = simulate(self.model, self.true_params, ctrl[0], ctrl, rate_hz, self.delay_steps)
        q = q + self.rng.normal(0.0, self.noise_std, q.shape)
        return Trajectory(t=np.arange(len(ctrl)) / rate_hz, q=q, ctrl=ctrl, source="synthetic")
