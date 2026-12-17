"""Mounting study for two SO-100 arms: sweep base separation and toe-in, write a table, figure and the pick.

For each mounting: share of a 60 x 30 cm work area that both arms reach at table height, share that at least
one reaches, and how often the arms touch when both tools are inside the work area. The pick is the mounting
with the most two-arm coverage among those with a collision rate at or under MAX_COLLISION.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from so100sysid.bimanual import TABLE_SLAB, TASK_REGION, collision_rate, place, sample_reach, task_region_metrics

MAX_COLLISION = 0.10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=160_000)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--out", default="results/bimanual")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    reach = sample_reach(a.samples, seed=0)
    seps = np.round(np.arange(0.15, 0.701, 0.05), 2)
    toes = np.arange(0, 31, 5)
    rows = []
    for s in seps:
        for t in toes:
            r = task_region_metrics(reach, float(s), float(t))
            r["collision_rate"] = collision_rate(reach, float(s), float(t), pairs=a.pairs)
            rows.append(r)
    grid = {k: np.array([r[k] for r in rows]).reshape(len(seps), len(toes)) for k in rows[0]}
    ok = [r for r in rows if r["collision_rate"] <= MAX_COLLISION and r["either_fraction"] >= 0.99]
    best = max(ok, key=lambda r: (r["both_fraction"], -r["collision_rate"]))

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ext = (toes[0] - 2.5, toes[-1] + 2.5, seps[0] - 0.025, seps[-1] + 0.025)
    for k, (key, title) in enumerate(
        [("both_fraction", "work area reached by both arms"), ("collision_rate", "arms touch (random pose pairs)")]
    ):
        im = ax[k].imshow(grid[key], origin="lower", aspect="auto", extent=ext, vmin=0, vmax=1 if k == 0 else None)
        ax[k].set(xlabel="toe-in (deg)", ylabel="base separation (m)", title=title)
        ax[k].plot(best["toe_in_deg"], best["separation_m"], "r*", ms=14)
        fig.colorbar(im, ax=ax[k])
    pts = reach.points[(reach.points[:, 2] >= TABLE_SLAB[0]) & (reach.points[:, 2] <= TABLE_SLAB[1])]
    for side, sign in (("left", -1), ("right", 1)):
        p = place(pts[::4], sign * best["separation_m"] / 2, sign * best["toe_in_deg"])
        ax[2].scatter(p[:, 0], p[:, 1], s=1, alpha=0.08, label=f"{side} arm")
    (x0, x1), (y0, y1) = TASK_REGION
    ax[2].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k", lw=1.5, label="work area"))
    ax[2].set(
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
        title=f"pick: {best['separation_m']:.2f} m apart, {best['toe_in_deg']:.0f}° toe-in",
    )
    ax[2].legend(markerscale=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "mounting_sweep.png", dpi=130)

    meta = {
        "samples": a.samples,
        "pairs": a.pairs,
        "table_slab_m": TABLE_SLAB,
        "work_area_m": TASK_REGION,
        "max_collision": MAX_COLLISION,
        "best": best,
        "rows": rows,
    }
    (out / "sweep.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(best, indent=1))
    for r in rows:
        if r["toe_in_deg"] in (0, best["toe_in_deg"]):
            print(
                f"{r['separation_m']:.2f} m {r['toe_in_deg']:>2.0f}°  both {r['both_fraction']:.2f}  "
                f"either {r['either_fraction']:.2f}  touch {r['collision_rate']:.2f}"
            )


if __name__ == "__main__":
    main()
