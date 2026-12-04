import numpy as np
import pandas as pd

from so100sysid.lerobot_data import read_episode, to_sim_frame, validate
from so100sysid.model import joint_ranges, load_model

FPS = 30.0


def _frame(n=60, deg=False, episode=0):
    t = np.arange(n) / FPS
    mid = np.append(_ranges().mean(axis=1), 0.0)  # 5 arm joints + gripper
    q = mid + np.stack([0.3 * np.sin(t + j) for j in range(6)], axis=1)
    if deg:
        q = np.degrees(q) + 90.0  # real logs: degrees around a calibration offset
    return pd.DataFrame(
        {
            "timestamp": t.astype(np.float32),
            "episode_index": episode,
            "observation.state": list(q.astype(np.float32)),
            "action": list((q + 0.01).astype(np.float32)),
        }
    )


def _ranges():
    return joint_ranges(load_model())


def test_read_episode_picks_arm_joints_and_episode():
    df = pd.concat([_frame(episode=0), _frame(n=30, episode=1)])
    tr = read_episode(df, 1, "repo/x")
    assert tr.q.shape == (30, 5) and tr.ctrl.shape == (30, 5)
    assert tr.source == "repo/x:1"


def test_validate_clean_episode_no_issues():
    assert validate(read_episode(_frame(), 0, "r"), FPS, _ranges()) == []


def test_validate_flags_degrees():
    kinds = [i.kind for i in validate(read_episode(_frame(deg=True), 0, "r"), FPS, _ranges())]
    assert "unit_mismatch" in kinds


def test_validate_flags_dropped_frame():
    df = _frame()
    df.loc[30:, "timestamp"] += 1 / FPS
    kinds = [i.kind for i in validate(read_episode(df, 0, "r"), FPS, _ranges())]
    assert kinds == ["dt_jitter"]


def test_validate_flags_backwards_time():
    df = _frame()
    df.loc[10, "timestamp"] = df.loc[8, "timestamp"]
    assert "non_monotonic_time" in [i.kind for i in validate(read_episode(df, 0, "r"), FPS, _ranges())]


def test_validate_flags_nan():
    df = _frame()
    df.at[5, "observation.state"] = np.full(6, np.nan, dtype=np.float32)
    assert "nan" in [i.kind for i in validate(read_episode(df, 0, "r"), FPS, _ranges())]


def test_to_sim_frame_converts_and_offsets():
    tr = read_episode(_frame(), 0, "r")
    tr.q[:] = 90.0
    tr.ctrl[:] = 90.0
    out = to_sim_frame(tr, "deg", sign=-np.ones(5), offset_rad=np.full(5, 0.1))
    assert np.allclose(out.q, -np.pi / 2 + 0.1) and np.allclose(out.ctrl, -np.pi / 2 + 0.1)


def test_validate_flags_out_of_range():
    tr = read_episode(_frame(), 0, "r")
    tr.q[:, 1] = 1.0  # Pitch range is [-3.32, 0.174]
    assert [i.kind for i in validate(tr, FPS, _ranges())] == ["out_of_range"]


def test_detect_unit():
    from so100sysid.lerobot_data import detect_unit

    assert detect_unit(np.array([[0.1, -2.0], [3.0, 1.0]])) == "rad"
    assert detect_unit(np.array([[10.0, -89.8], [123.6, 50.0]])) == "deg"  # |q| > 100: cannot be ±100-normalised
    assert detect_unit(np.array([[-100.0, 20.0], [100.0, 99.0]])) == "ambiguous"  # degrees or ±100-normalised


def test_centring_offsets_respect_sign():
    from so100sysid.lerobot_data import centring_offsets

    ranges = _ranges()
    q_log = np.array([[0.2] * 5, [0.6] * 5])  # radians, centre 0.4
    for sign in (np.ones(5), -np.ones(5)):
        off = centring_offsets(q_log, sign, ranges)
        q_sim = sign * q_log + off
        assert np.allclose(q_sim.mean(axis=0), ranges.mean(axis=1))


def test_split_rejects_overlap():
    import pytest

    from so100sysid.lerobot_data import split_episodes

    assert split_episodes("0-7", "8-11") == {"train": list(range(8)), "test": [8, 9, 10, 11]}
    with pytest.raises(ValueError, match="overlap"):
        split_episodes("0-9", "8-11")
