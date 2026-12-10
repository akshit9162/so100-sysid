"""Stage 1: identify a synthetic 'real' arm whose parameters we know."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from so100sysid.excite import multisine
from so100sysid.gap import gap_report
from so100sysid.identify import identify
from so100sysid.model import ParamSet, load_model, nominal_params
from so100sysid.plant import SyntheticPlant
from so100sysid.plot import tracking_plot
from so100sysid.rollout import simulate

RATE = 30.0
TRUE_SCALE = {"damping": 1.8, "armature": 0.6, "frictionloss": 2.0, "kp": 0.7}


def as_lists(p: ParamSet) -> dict:
    return {k: np.asarray(v).tolist() for k, v in asdict(p).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--n-train", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--noise-std", type=float, default=0.002)
    ap.add_argument("--plant-delay", type=int, default=1)
    ap.add_argument("--jac", choices=["fd", "mjx"], default="fd", help="final fit's Jacobian")
    ap.add_argument("--out", default="results/synthetic.json")
    args = ap.parse_args()

    model = load_model()
    nominal = nominal_params(model)
    truth = nominal.copy()
    for field, s in TRUE_SCALE.items():
        setattr(truth, field, getattr(truth, field) * s)

    plant = SyntheticPlant(model, truth, args.noise_std, args.plant_delay, seed=args.seed)
    seeds = [args.seed * 1000 + i for i in range(args.n_train + args.n_test)]
    trajs = [plant.record(multisine(model, args.duration, RATE, seed=s), RATE) for s in seeds]
    train, test = trajs[: args.n_train], trajs[args.n_train :]

    gap_before = gap_report(model, nominal, test, RATE)
    # Lag against the nominal model mixes latency with slow dynamics, so pick the delay
    # by a short fit at each candidate and keep the one that explains the training data best.
    screen = {d: identify(model, train, nominal, RATE, delay_steps=d, max_nfev=10).cost for d in range(4)}
    delay_est = min(screen, key=screen.get)
    t_fit = time.perf_counter()
    res = identify(model, train, nominal, RATE, delay_steps=delay_est, jac=args.jac)
    fit_wall_s = time.perf_counter() - t_fit
    gap_after = gap_report(model, res.params, test, RATE, delay_steps=delay_est)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": vars(args)
        | {
            "rate_hz": RATE,
            "true_scale": TRUE_SCALE,
            "train_seeds": seeds[: args.n_train],
            "test_seeds": seeds[args.n_train :],
        },
        "delay_steps_true": args.plant_delay,
        "delay_steps_estimated": delay_est,
        "delay_screen_cost": screen,
        "params": {"true": as_lists(truth), "nominal": as_lists(nominal), "identified": as_lists(res.params)},
        "identify": {
            "cost_initial": res.history[0],
            "cost_final": res.cost,
            "nfev": res.nfev,
            "jac": args.jac,
            "wall_s": fit_wall_s,
        },
        "gap_before": gap_before,
        "gap_after": gap_after,
    }
    out.write_text(json.dumps(report, indent=2))

    tr = test[0]
    tracking_plot(
        tr.t,
        {
            "measured": tr.q,
            "nominal sim": simulate(model, nominal, tr.q[0], tr.ctrl, RATE),
            "identified sim": simulate(model, res.params, tr.q[0], tr.ctrl, RATE, delay_est),
        },
        "Stage 1 (synthetic plant), held-out trajectory",
        str(out.with_name("synthetic_tracking.png")),
    )
    print(
        f"delay est {delay_est} (true {args.plant_delay}); held-out mean RMSE "
        f"{gap_before['mean_rmse_rad']:.4f} -> {gap_after['mean_rmse_rad']:.4f} rad"
    )


if __name__ == "__main__":
    main()
