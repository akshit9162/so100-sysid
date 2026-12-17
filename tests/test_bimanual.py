import mujoco
import numpy as np
import pytest

from so100sysid.bimanual import Reach, place, sample_reach, shared_metrics, tool_point


@pytest.fixture(scope="module")
def reach() -> Reach:
    return sample_reach(40_000, seed=0)  # fewer leaves 2 cm table cells empty and undercounts coverage


def test_tool_point_is_beyond_the_jaw_origin():
    p = tool_point()
    assert 0.04 < np.linalg.norm(p) < 0.15


def test_reach_is_within_arm_length(reach):
    r = np.linalg.norm(reach.points[:, :2], axis=1)
    assert r.max() < 0.55 and r.max() > 0.3
    assert (reach.manipulability >= 0).all()


def test_place_rotates_forward_axis_then_translates():
    # arm frame forward is -y; yaw=0 in world means facing +y, so the point (0,-1,0) maps to (x0, +1, 0)
    p = place(np.array([[0.0, -1.0, 0.0]]), x=0.5, yaw_deg=0.0)
    assert np.allclose(p, [[0.5, 1.0, 0.0]])
    q = place(np.array([[0.0, -1.0, 0.0]]), x=0.0, yaw_deg=90.0)  # +90 turns forward from +y to -x
    assert np.allclose(q, [[-1.0, 0.0, 0.0]], atol=1e-9)


def test_far_apart_arms_share_nothing(reach):
    m = shared_metrics(reach, separation=1.5, toe_in_deg=0.0)
    assert m["shared_area_m2"] == 0.0 and m["shared_volume_m3"] == 0.0


def test_closer_arms_share_more(reach):
    near = shared_metrics(reach, separation=0.3, toe_in_deg=0.0)
    far = shared_metrics(reach, separation=0.6, toe_in_deg=0.0)
    assert near["shared_area_m2"] > far["shared_area_m2"] > 0


def test_toe_in_moves_reach_toward_the_middle(reach):
    flat = shared_metrics(reach, separation=0.6, toe_in_deg=0.0)
    inward = shared_metrics(reach, separation=0.6, toe_in_deg=20.0)
    assert inward["shared_area_m2"] > flat["shared_area_m2"]


def test_task_region_either_covers_at_least_both(reach):
    from so100sysid.bimanual import task_region_metrics

    m = task_region_metrics(reach, separation=0.4, toe_in_deg=10.0)
    assert 0 <= m["both_fraction"] <= m["either_fraction"] <= 1


def test_closer_arms_share_more_of_the_work_area(reach):
    from so100sysid.bimanual import task_region_metrics

    both = [task_region_metrics(reach, s, 0.0)["both_fraction"] for s in (0.2, 0.4, 1.2)]
    assert both[0] > both[1] > both[2]


def test_two_arm_model_has_both_arms_at_the_right_bases():
    from so100sysid.bimanual import two_arm_model

    m = two_arm_model(0.5, 0.0)
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    assert np.allclose(d.body("L_Base").xpos, [-0.25, 0, 0]) and np.allclose(d.body("R_Base").xpos, [0.25, 0, 0])


def test_collision_rate_falls_as_arms_move_apart(reach):
    from so100sysid.bimanual import collision_rate

    near, far = collision_rate(reach, 0.15, 0.0, pairs=150), collision_rate(reach, 0.6, 0.0, pairs=150)
    assert near > far
    assert collision_rate(reach, 2.0, 0.0) == 0.0
