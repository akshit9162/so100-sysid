"""Stage 2: identify the SO-100 model against real teleoperation logs from a LeRobot dataset."""

import argparse
import itertools
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from so100sysid.gap import gap_report
from so100sysid.identify import identify
from so100sysid.lerobot_data import (
    centring_offsets,
    detect_unit,
    download_dataset,
    read_episode,
    split_episodes,
    to_sim_frame,
    validate,
)
from so100sysid.model import ARM_JOINTS, joint_ranges, load_model, nominal_params
from so100sysid.plot import tracking_plot
from so100sysid.rollout import simulate

GRAVITY_JOINTS = (1, 2, 3)  # Pitch, Elbow, Wrist_Pitch: the only joints whose sign changes the physics


SCREEN_NFEV = 15


def delayed_command_rmse(trajs, k: int) -> float:
    """Naive baseline: the arm is exactly where it was commanded k frames ago."""
    err = np.concatenate([tr.q[k:] - tr.ctrl[: len(tr.ctrl) - k] for tr in trajs])
    return float(np.sqrt(np.mean(err**2, axis=0)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="lerobot/svla_so100_pickplace")
    ap.add_argument("--train-episodes", default="0-7")
    ap.add_argument("--test-episodes", default="8-11")
    ap.add_argument("--max-delay", type=int, default=5)
    ap.add_argument("--unit", choices=["auto", "deg", "rad"], default="auto")
    ap.add_argument("--seed", type=int, default=0)  # recorded for provenance; the fit is deterministic
    ap.add_argument("--jac", choices=["fd", "mjx"], default="fd", help="final fit's Jacobian")
    ap.add_argument("--out", default="results/real.json")
    args = ap.parse_args()

    model = load_model()
    ranges = joint_ranges(model)
    df, fps = download_dataset(args.repo_id, Path("cache/hf"))

    episodes = split_episodes(args.train_episodes, args.test_episodes)
    raw = {ep: read_episode(df, ep, args.repo_id) for ep in episodes["train"] + episodes["test"]}
    detected = detect_unit(np.concatenate([raw[e].q for e in episodes["train"]]))
    unit = detected if args.unit == "auto" else args.unit
    if unit == "ambiguous":
        raise SystemExit(
            "logs fit within ±100: degrees or ±100-normalised? Pass --unit after checking the dataset card"
        )
    if args.unit != "auto" and detected not in (args.unit, "ambiguous"):
        raise SystemExit(f"--unit {args.unit} but the logs look like {detected}")
    issues = {ep: [asdict(i) for i in validate(tr, fps, ranges)] for ep, tr in raw.items()}
    # unit_mismatch is expected (logs are in degrees) and handled by the conversion below.
    dropped = {ep: [i for i in iss if i["kind"] != "unit_mismatch"] for ep, iss in issues.items()}
    dropped = {ep: iss for ep, iss in dropped.items() if iss}
    keep = {k: [e for e in v if e not in dropped] for k, v in episodes.items()}

    # Start with each joint's logged range centred in the model's range (for that sign);
    # offsets are then fitted. Centring per sign keeps flipped candidates inside the joint range.
    to_rad = np.radians if unit == "deg" else np.asarray
    logged = to_rad(np.concatenate([raw[e].q for e in keep["train"]]))

    def frame(sign: np.ndarray) -> dict[str, list]:
        off = centring_offsets(logged, sign, ranges)
        return {k: [to_sim_frame(raw[e], unit, sign, off) for e in v] for k, v in keep.items()}

    nominal = nominal_params(model)
    plus = np.ones(5)
    data = frame(plus)
    delay_screen = {
        d: identify(model, data["train"], nominal, fps, delay_steps=d, max_nfev=SCREEN_NFEV, fit_offsets=True).cost
        for d in range(args.max_delay + 1)
    }
    delay = min(delay_screen, key=delay_screen.get)

    sign_screen = {}
    for flips in itertools.product((1.0, -1.0), repeat=len(GRAVITY_JOINTS)):
        sign = plus.copy()
        sign[list(GRAVITY_JOINTS)] = flips
        cost = identify(
            model, frame(sign)["train"], nominal, fps, delay_steps=delay, max_nfev=SCREEN_NFEV, fit_offsets=True
        ).cost
        sign_screen[",".join(f"{s:+.0f}" for s in sign)] = cost
    sign = np.array([float(s) for s in min(sign_screen, key=sign_screen.get).split(",")])
    offset0 = centring_offsets(logged, sign, ranges)
    data = frame(sign)
    # Range check in the model frame (raw degree logs skip it in validate): drop, don't clamp silently.
    range_dropped = {}
    for split in ("train", "test"):
        kept = []
        for tr in data[split]:
            bad = [i for i in validate(tr, fps, ranges) if i.kind == "out_of_range"]
            if bad:
                range_dropped[tr.source] = [asdict(i) for i in bad]
            else:
                kept.append(tr)
        data[split] = kept
    if not data["train"] or not data["test"]:
        raise SystemExit(f"range check left no train or test episodes: {list(range_dropped)}")

    t_fit = time.perf_counter()
    res = identify(model, data["train"], nominal, fps, delay_steps=delay, fit_offsets=True, jac=args.jac)
    fit_wall_s = time.perf_counter() - t_fit
    shifted = lambda trs: [  # noqa: E731
        type(tr)(tr.t, tr.q + res.offsets_rad, tr.ctrl + res.offsets_rad, tr.source) for tr in trs
    ]
    gap_before = gap_report(model, nominal, data["test"], fps)
    k_naive = min(range(args.max_delay + 1), key=lambda k: delayed_command_rmse(data["train"], k))
    naive = {"delay_frames": k_naive, "mean_rmse_rad": delayed_command_rmse(data["test"], k_naive)}
    lo, hi = ranges.T
    fitted_q = np.concatenate([tr.q + res.offsets_rad for tr in data["train"] + data["test"]])
    out_of_range_frac = float(np.mean((fitted_q < lo) | (fitted_q > hi)))
    gap_after = gap_report(model, res.params, shifted(data["test"]), fps, delay_steps=delay)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": vars(args) | {"fps": fps, "joints": list(ARM_JOINTS)},
        "unit": {"detected": detected, "used": unit},
        "episodes": {
            "requested": episodes,
            "used": keep,
            "dropped": {str(k): v for k, v in dropped.items()},
            "dropped_out_of_range": range_dropped,
        },
        "validation_issues": {str(k): v for k, v in issues.items()},
        "delay_screen_cost": delay_screen,
        "delay_steps": delay,
        "sign_screen_cost": sign_screen,
        "sign": sign.tolist(),
        "offset_init_rad": offset0.tolist(),
        "offset_fit_rad": (offset0 + res.offsets_rad).tolist(),
        "params": {
            "nominal": {k: np.asarray(v).tolist() for k, v in asdict(nominal).items()},
            "identified": {k: np.asarray(v).tolist() for k, v in asdict(res.params).items()},
        },
        "identify": {
            "cost_initial": res.history[0],
            "cost_final": res.cost,
            "nfev": res.nfev,
            "jac": args.jac,
            "wall_s": fit_wall_s,
        },
        "screen_max_nfev": SCREEN_NFEV,
        "out_of_range_fraction_after_fit": out_of_range_frac,
        "baseline_delayed_command": naive,
        "gap_before": gap_before,
        "gap_after": gap_after,
    }
    out.write_text(json.dumps(report, indent=2))

    tr, trs = data["test"][0], shifted(data["test"][:1])[0]
    tracking_plot(
        tr.t - tr.t[0],
        {
            "measured": tr.q,
            "nominal sim": simulate(model, nominal, tr.q[0], tr.ctrl, fps),
            "identified sim": simulate(model, res.params, trs.q[0], trs.ctrl, fps, delay) - res.offsets_rad,
        },
        f"Stage 2 (real SO-100 logs, {tr.source}), held-out episode",
        str(out.with_name("real_tracking.png")),
    )
    print(
        f"unit {unit}, delay {delay} steps, sign {sign.tolist()}, dropped {list(dropped)} {list(range_dropped)}; "
        f"held-out mean RMSE naive {naive['mean_rmse_rad']:.4f}, nominal {gap_before['mean_rmse_rad']:.4f} -> "
        f"identified {gap_after['mean_rmse_rad']:.4f} rad"
    )


if __name__ == "__main__":
    main()
