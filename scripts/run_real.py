"""Stage 2: identify the SO-100 model against real teleoperation logs from a LeRobot dataset."""

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from so100sysid.gap import gap_report
from so100sysid.identify import identify
from so100sysid.lerobot_data import download_dataset, read_episode, to_sim_frame, validate
from so100sysid.model import ARM_JOINTS, load_model, joint_ranges, nominal_params
from so100sysid.plot import tracking_plot
from so100sysid.rollout import simulate

GRAVITY_JOINTS = (1, 2, 3)  # Pitch, Elbow, Wrist_Pitch: the only joints whose sign changes the physics


def episode_range(spec: str) -> list[int]:
    a, b = spec.split("-")
    return list(range(int(a), int(b) + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="lerobot/svla_so100_pickplace")
    ap.add_argument("--train-episodes", default="0-7")
    ap.add_argument("--test-episodes", default="8-11")
    ap.add_argument("--max-delay", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)  # recorded for provenance; the fit is deterministic
    ap.add_argument("--out", default="results/real.json")
    args = ap.parse_args()

    model = load_model()
    ranges = joint_ranges(model)
    df, fps = download_dataset(args.repo_id, Path("cache/hf"))

    episodes = {"train": episode_range(args.train_episodes), "test": episode_range(args.test_episodes)}
    raw = {ep: read_episode(df, ep, args.repo_id) for ep in episodes["train"] + episodes["test"]}
    issues = {ep: [asdict(i) for i in validate(tr, fps, ranges)] for ep, tr in raw.items()}
    # unit_mismatch is expected (logs are in degrees) and handled by the conversion below.
    dropped = {ep: [i for i in iss if i["kind"] != "unit_mismatch"] for ep, iss in issues.items()}
    dropped = {ep: iss for ep, iss in dropped.items() if iss}
    keep = {k: [e for e in v if e not in dropped] for k, v in episodes.items()}

    # Start with each joint's logged range centred in the model's range; offsets are then fitted.
    logged = np.radians(np.concatenate([raw[e].q for e in keep["train"]]))
    offset0 = ranges.mean(axis=1) - (logged.min(0) + logged.max(0)) / 2

    def frame(sign: np.ndarray) -> dict[str, list]:
        return {k: [to_sim_frame(raw[e], "deg", sign, offset0) for e in v] for k, v in keep.items()}

    nominal = nominal_params(model)
    plus = np.ones(5)
    data = frame(plus)
    delay_screen = {
        d: identify(model, data["train"], nominal, fps, delay_steps=d, max_nfev=8, fit_offsets=True).cost
        for d in range(args.max_delay + 1)
    }
    delay = min(delay_screen, key=delay_screen.get)

    sign_screen = {}
    for flips in itertools.product((1.0, -1.0), repeat=len(GRAVITY_JOINTS)):
        sign = plus.copy()
        sign[list(GRAVITY_JOINTS)] = flips
        cost = identify(model, frame(sign)["train"], nominal, fps, delay_steps=delay, max_nfev=8, fit_offsets=True).cost
        sign_screen[",".join(f"{s:+.0f}" for s in sign)] = cost
    sign = np.array([float(s) for s in min(sign_screen, key=sign_screen.get).split(",")])
    data = frame(sign)

    res = identify(model, data["train"], nominal, fps, delay_steps=delay, fit_offsets=True)
    shifted = lambda trs: [  # noqa: E731
        type(tr)(tr.t, tr.q + res.offsets_rad, tr.ctrl + res.offsets_rad, tr.source) for tr in trs
    ]
    gap_before = gap_report(model, nominal, data["test"], fps)
    gap_after = gap_report(model, res.params, shifted(data["test"]), fps, delay_steps=delay)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": vars(args) | {"fps": fps, "joints": list(ARM_JOINTS)},
        "episodes": {"requested": episodes, "used": keep, "dropped": {str(k): v for k, v in dropped.items()}},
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
        "identify": {"cost_initial": res.history[0], "cost_final": res.cost, "nfev": res.nfev},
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
    print(f"delay {delay} steps, sign {sign.tolist()}, dropped {list(dropped)}; held-out mean RMSE "
          f"{gap_before['mean_rmse_rad']:.4f} -> {gap_after['mean_rmse_rad']:.4f} rad")


if __name__ == "__main__":
    main()
