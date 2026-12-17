"""Mounting study for two SO-100 arms on one table: how far apart, and how much toe-in.

Each arm's reachable tool points are sampled once in its own base frame, then placed in the world for every
candidate mounting. Arms sit on the table (z = 0) facing +y; the right arm is at +x. Toe-in turns both arms
toward the middle. Arm-to-arm contact is checked in a two-arm MuJoCo scene; payload and cables are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from so100sysid.model import ARM_JOINTS, load_model

TABLE_SLAB = (0.0, 0.10)  # tool heights (m) counted as working on the table top
CELL = 0.02  # grid cell (m) for areas and volumes


@dataclass(frozen=True)
class Reach:
    points: np.ndarray  # (n, 3) tool points in the arm's base frame
    manipulability: np.ndarray  # (n,) Yoshikawa measure of the 3 x 5 position Jacobian
    q: np.ndarray  # (n, 5) arm joint angles that produced each point


def tool_point(model: mujoco.MjModel | None = None) -> np.ndarray:
    """Fingertip in the Fixed_Jaw body frame: the jaw collision-mesh vertex farthest from the body origin."""
    m = model or load_model()
    body = m.body("Fixed_Jaw").id
    best = np.zeros(3)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] == 0:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])
        in_body = v @ rot.reshape(3, 3).T + m.geom_pos[g]
        far = in_body[np.argmax(np.linalg.norm(in_body, axis=1))]
        if np.linalg.norm(far) > np.linalg.norm(best):
            best = far
    return best


def sample_reach(n: int = 20_000, seed: int = 0) -> Reach:
    m = load_model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    dadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    lo = np.array([m.joint(j).range[0] for j in ARM_JOINTS])
    hi = np.array([m.joint(j).range[1] for j in ARM_JOINTS])
    tip = tool_point(m)
    body = m.body("Fixed_Jaw").id
    base = m.body("Base").id
    jacp = np.zeros((3, m.nv))
    pts, man = np.empty((n, 3)), np.empty(n)
    qs = rng.uniform(lo, hi, size=(n, len(ARM_JOINTS)))
    for i, q in enumerate(qs):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        world = d.xpos[body] + d.xmat[body].reshape(3, 3) @ tip
        mujoco.mj_jac(m, d, jacp, None, world, body)
        j = jacp[:, dadr]
        man[i] = np.sqrt(max(np.linalg.det(j @ j.T), 0.0))
        pts[i] = d.xmat[base].reshape(3, 3).T @ (world - d.xpos[base])
    return Reach(pts, man, qs)


def place(points: np.ndarray, x: float, yaw_deg: float) -> np.ndarray:
    """Arm frame -> world: turn the arm's forward (-y) to face +y, apply yaw (CCW, degrees), shift to (x, 0, 0)."""
    a = np.pi + np.deg2rad(yaw_deg)
    rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return points @ rz.T + np.array([x, 0.0, 0.0])


def _cells(points: np.ndarray, values: np.ndarray, dims: int) -> dict[tuple[int, ...], float]:
    """Best value per grid cell (2-D uses x, y; 3-D uses x, y, z)."""
    keys = np.floor(points[:, :dims] / CELL).astype(int)
    order = np.argsort(values)  # later (larger) values overwrite smaller ones
    return {tuple(k): float(v) for k, v in zip(keys[order], values[order], strict=True)}


def shared_metrics(reach: Reach, separation: float, toe_in_deg: float) -> dict[str, float]:
    keep = reach.points[:, 2] >= 0.0  # the table is at the base plane
    p, w = reach.points[keep], reach.manipulability[keep]
    left = place(p, -separation / 2, -toe_in_deg)
    right = place(p, separation / 2, toe_in_deg)
    lo, hi = TABLE_SLAB
    sl, sr = (left[:, 2] >= lo) & (left[:, 2] <= hi), (right[:, 2] >= lo) & (right[:, 2] <= hi)
    area = _cells(left[sl], w[sl], 2).keys() & _cells(right[sr], w[sr], 2).keys()
    vl, vr = _cells(left, w, 3), _cells(right, w, 3)
    both = vl.keys() & vr.keys()
    dex = [min(vl[k], vr[k]) for k in both]
    return {
        "separation_m": separation,
        "toe_in_deg": toe_in_deg,
        "shared_area_m2": len(area) * CELL**2,
        "shared_volume_m3": len(both) * CELL**3,
        "shared_manipulability": float(np.mean(dex)) if dex else 0.0,
        "single_arm_area_m2": len(_cells(left[sl], w[sl], 2)) * CELL**2,
    }


TASK_REGION = ((-0.30, 0.30), (0.10, 0.40))  # x, y (m): a 60 x 30 cm work area in front of the bases


def task_region_metrics(
    reach: Reach, separation: float, toe_in_deg: float, region: tuple[tuple[float, float], ...] = TASK_REGION
) -> dict[str, float]:
    """Share of the work area that both arms (and at least one arm) reach at table-top height."""
    lo, hi = TABLE_SLAB
    keep = (reach.points[:, 2] >= lo) & (reach.points[:, 2] <= hi)
    p, w = reach.points[keep], reach.manipulability[keep]
    (x0, x1), (y0, y1) = region
    xs = np.arange(np.floor(x0 / CELL), np.ceil(x1 / CELL)).astype(int)
    ys = np.arange(np.floor(y0 / CELL), np.ceil(y1 / CELL)).astype(int)
    cells = {(int(i), int(j)) for i in xs for j in ys}
    cl = _cells(place(p, -separation / 2, -toe_in_deg), w, 2)
    cr = _cells(place(p, separation / 2, toe_in_deg), w, 2)
    both = [c for c in cells if c in cl and c in cr]
    either = [c for c in cells if c in cl or c in cr]
    return {
        "separation_m": separation,
        "toe_in_deg": toe_in_deg,
        "both_fraction": len(both) / len(cells),
        "either_fraction": len(either) / len(cells),
        "both_manipulability": float(np.mean([min(cl[c], cr[c]) for c in both])) if both else 0.0,
    }


ARM_XML = Path(__file__).resolve().parents[2] / "assets" / "trs_so_arm100" / "so_arm100.xml"


def two_arm_model(separation: float, toe_in_deg: float) -> mujoco.MjModel:
    """Two SO-100 arms ("L_", "R_") mounted with the same convention as `place`."""
    parent = mujoco.MjSpec()
    for prefix, x, yaw in (("L_", -separation / 2, -toe_in_deg), ("R_", separation / 2, toe_in_deg)):
        child = mujoco.MjSpec.from_file(str(ARM_XML))
        parent.option.cone, parent.option.impratio = child.option.cone, child.option.impratio  # keep arm physics
        a = np.pi + np.deg2rad(yaw)
        frame = parent.worldbody.add_frame(pos=[x, 0.0, 0.0], quat=[np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
        parent.attach(child, frame=frame, prefix=prefix)
    return parent.compile()


def collision_rate(
    reach: Reach,
    separation: float,
    toe_in_deg: float,
    pairs: int = 400,
    seed: int = 0,
    region: tuple[tuple[float, float], ...] | None = None,
) -> float:
    """Fraction of random pose pairs, both tools inside the shared work area, in which the arms touch."""
    (x0, x1), (y0, y1) = region or TASK_REGION
    lo, hi = TABLE_SLAB

    def inside(p: np.ndarray) -> np.ndarray:
        return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1) & (p[:, 2] >= lo) & (p[:, 2] <= hi)

    left = np.flatnonzero(inside(place(reach.points, -separation / 2, -toe_in_deg)))
    right = np.flatnonzero(inside(place(reach.points, separation / 2, toe_in_deg)))
    if not len(left) or not len(right):
        return 0.0
    m = two_arm_model(separation, toe_in_deg)
    d = mujoco.MjData(m)
    adr = {p: [m.joint(p + j).qposadr[0] for j in ARM_JOINTS] for p in ("L_", "R_")}
    arm_of = np.array([m.body(m.geom_bodyid[g]).name[:2] for g in range(m.ngeom)])
    rng = np.random.default_rng(seed)
    hits = 0
    for li, ri in zip(rng.choice(left, pairs), rng.choice(right, pairs), strict=True):
        d.qpos[adr["L_"]] = reach.q[li]
        d.qpos[adr["R_"]] = reach.q[ri]
        mujoco.mj_fwdPosition(m, d)
        c = d.contact[: d.ncon]
        hits += bool(np.any(arm_of[c.geom1] != arm_of[c.geom2]))
    return hits / pairs
