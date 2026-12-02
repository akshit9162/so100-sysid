"""Multisine excitation: per-joint sums of sinusoids inside the joint range."""

import mujoco
import numpy as np

from so100sysid.model import joint_ranges


def multisine(
    model: mujoco.MjModel,
    duration_s: float,
    rate_hz: float,
    seed: int,
    n_freqs: int = 5,
    f_range: tuple[float, float] = (0.1, 0.5),  # faster saturates the 3.5 N·m servos
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration_s * rate_hz))) / rate_hz
    lo, hi = joint_ranges(model).T
    span = hi - lo
    # Centre on the model's "home" pose, pulled into the inner half of each range,
    # and keep the amplitude at half the distance to the nearer limit: wider or faster
    # excitation saturates the 3.5 N·m servos, which hides kp and damping from the fit.
    centre = np.clip(model.key("home").qpos[: lo.size], lo + 0.25 * span, hi - 0.25 * span)
    amplitude = 0.5 * np.minimum(centre - lo, hi - centre)
    out = np.empty((t.size, lo.size))
    for j in range(lo.size):
        freqs = rng.uniform(*f_range, n_freqs)
        phases = rng.uniform(0, 2 * np.pi, n_freqs)
        wave = np.sin(2 * np.pi * freqs[:, None] * t + phases[:, None]).sum(0)
        out[:, j] = centre[j] + amplitude[j] * wave / n_freqs  # |wave| <= n_freqs
    return out
