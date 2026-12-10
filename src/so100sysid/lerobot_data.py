"""Load SO-100 episodes from a LeRobot (v3.0) dataset and check them before fitting."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

from so100sysid.types import Trajectory

N_ARM = 5


@dataclass
class Issue:
    episode: str
    kind: str  # non_monotonic_time | dt_jitter | nan | unit_mismatch | out_of_range
    detail: str


def download_dataset(repo_id: str, cache_dir: Path) -> tuple[pd.DataFrame, float]:
    """All frames of the dataset (v3.0 keeps every episode in a few shared files) and its fps."""
    get = lambda f: hf_hub_download(repo_id, f, repo_type="dataset", cache_dir=str(cache_dir))  # noqa: E731
    info = json.loads(Path(get("meta/info.json")).read_text())
    if not info["codebase_version"].startswith("v3"):
        raise ValueError(f"{repo_id} is LeRobot {info['codebase_version']}; this loader reads v3.x")
    files = sorted(
        f for f in list_repo_files(repo_id, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")
    )
    cols = ["timestamp", "episode_index", "observation.state", "action"]
    return pd.concat([pd.read_parquet(get(f), columns=cols) for f in files], ignore_index=True), float(info["fps"])


def read_episode(df: pd.DataFrame, episode: int, repo_id: str) -> Trajectory:
    """Raw units kept; first 5 dims are the arm, the gripper is dropped."""
    e = df[df["episode_index"] == episode]
    return Trajectory(
        t=e["timestamp"].to_numpy(dtype=float),
        q=np.stack(e["observation.state"].to_numpy())[:, :N_ARM].astype(float),
        ctrl=np.stack(e["action"].to_numpy())[:, :N_ARM].astype(float),
        source=f"{repo_id}:{episode}",
    )


def validate(traj: Trajectory, fps: float, joint_range_rad: np.ndarray) -> list[Issue]:
    issues: list[Issue] = []
    add = lambda kind, detail: issues.append(Issue(traj.source, kind, detail))  # noqa: E731
    dt = np.diff(traj.t)
    if np.any(dt <= 0):
        add("non_monotonic_time", f"{int(np.sum(dt <= 0))} non-increasing timestamps")
    elif np.any(np.abs(dt - 1 / fps) > 0.25 / fps):
        add("dt_jitter", f"{int(np.sum(np.abs(dt - 1 / fps) > 0.25 / fps))} gaps off 1/fps by >25%")
    if np.isnan(traj.q).any() or np.isnan(traj.ctrl).any():
        add("nan", "NaN in state or action")
        return issues
    if np.abs(traj.q).max() > 2 * np.pi:
        add("unit_mismatch", f"max |q| = {np.abs(traj.q).max():.1f} > 2π: not radians ({detect_unit(traj.q)})")
    else:
        lo, hi = joint_range_rad.T
        if np.any(traj.q < lo) or np.any(traj.q > hi):
            add("out_of_range", "joint positions outside the model's joint range")
    return issues


def to_sim_frame(traj: Trajectory, unit: Literal["deg", "rad"], sign: np.ndarray, offset_rad: np.ndarray) -> Trajectory:
    """q_sim = sign * q_real (in radians) + offset, for both state and commands."""
    conv = np.radians if unit == "deg" else np.asarray
    f = lambda x: sign * conv(x) + offset_rad  # noqa: E731
    return replace(traj, q=f(traj.q), ctrl=f(traj.ctrl))


def detect_unit(q: np.ndarray) -> Literal["rad", "deg", "ambiguous"]:
    """Radians fit in ±2π; |q| > 100 can only be degrees; anything else might be ±100-normalised."""
    peak = float(np.abs(q).max())
    if peak <= 2 * np.pi:
        return "rad"
    return "deg" if peak > 100.0 else "ambiguous"


def centring_offsets(q_log_rad: np.ndarray, sign: np.ndarray, joint_range_rad: np.ndarray) -> np.ndarray:
    """Offsets that put the centre of sign * q_log at the centre of each model joint range."""
    centre = (q_log_rad.min(axis=0) + q_log_rad.max(axis=0)) / 2
    return joint_range_rad.mean(axis=1) - sign * centre


def split_episodes(train: str, test: str) -> dict[str, list[int]]:
    """'a-b' ranges, inclusive. Held-out evaluation means the two sets must not overlap."""
    parse = lambda s: list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))  # noqa: E731
    split = {"train": parse(train), "test": parse(test)}
    common = set(split["train"]) & set(split["test"])
    if common:
        raise ValueError(f"train and test episodes overlap: {sorted(common)}")
    return split
