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
    f_range: tuple[float, float] = (0.2, 2.0),
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(duration_s * rate_hz))) / rate_hz
    lo, hi = joint_ranges(model).T
    centre, half_span = (lo + hi) / 2, 0.8 * (hi - lo) / 2
    out = np.empty((t.size, lo.size))
    for j in range(lo.size):
        freqs = rng.uniform(*f_range, n_freqs)
        phases = rng.uniform(0, 2 * np.pi, n_freqs)
        wave = np.sin(2 * np.pi * freqs[:, None] * t + phases[:, None]).sum(0)
        out[:, j] = centre[j] + half_span[j] * wave / n_freqs  # |wave| <= n_freqs
    return out
