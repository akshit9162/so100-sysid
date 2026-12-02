from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    t: np.ndarray  # (T,) seconds
    q: np.ndarray  # (T, 5) measured joint positions
    ctrl: np.ndarray  # (T, 5) commanded joint positions
    source: str
