# SO-100 system identification in MuJoCo

[![CI](https://github.com/akshit9162/so100-sysid/actions/workflows/ci.yml/badge.svg)](https://github.com/akshit9162/so100-sysid/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

How far is a stock MuJoCo model of the SO-100 arm from the real robot, and how much of that gap can
per-joint system identification close?

This repo fits per-joint dynamics (joint damping, armature, Coulomb friction, servo gain) plus control
latency and calibration offsets for the 5 arm joints of the
[MuJoCo Menagerie SO-ARM100](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100).
It does that in two stages:

1. **Stage 1, synthetic plant.** The "real" arm is the same model with hidden parameters, 1 frame of latency and
   2 mrad sensor noise. The true answer is known, so this checks the method.
2. **Stage 2, real logs.** Teleoperation recordings of a physical SO-100 from the public LeRobot dataset
   [`lerobot/svla_so100_pickplace`](https://huggingface.co/datasets/lerobot/svla_so100_pickplace)
   (the data SmolVLA was fine-tuned on). No hardware of our own is involved.

Every gap number is measured on **held-out** trajectories or episodes that the fit never saw.

## Method

```
commanded joint positions (30 Hz)
        │
        ▼
 MuJoCo SO-100, position servos (kp, kv), joint damping / armature / friction,
 optional k-frame command delay, contacts off (free-space arm dynamics)
        │  simulate 16 physics substeps per control period
        ▼
 simulated joint positions ──► residual vs measured (per joint, / joint range)
        │
        ▼
 scipy least_squares on log-parameters (positivity), bounds ×/÷ 10 around the prior,
 forward-difference Jacobian computed column-parallel (MuJoCo releases the GIL)
```

- **Excitation (Stage 1):** per-joint sums of 5 sinusoids, 0.1–0.5 Hz, centred on the model's home pose and
  kept to half the distance to the nearer joint limit. Faster or wider excitation saturated the 3.5 N·m servos
  8–85 % of the time and drove the gripper into the floor, which hides kp and damping from the fit
  (`test_default_excitation_does_not_saturate_servos` pins this).
- **Latency:** lag against the *nominal* model overstates latency, because slow dynamics also look like lag
  (it read 2 frames when the truth was 1). Latency is instead chosen by short fits at each candidate delay,
  keeping the delay that explains the training data best.
- **Data checks (Stage 2):** every episode is validated before fitting: monotonic timestamps, frame-interval
  jitter, NaNs, unit mismatch (degrees vs radians), joint range. Findings for this dataset are in
  [`docs/data-notes.md`](docs/data-notes.md).
- **Calibration (Stage 2):** the real arm's zero and joint directions differ from the model's. Per-joint offsets
  are fitted jointly with the dynamics, and the signs of the three gravity-loaded joints are chosen by short fits.
  For the other two joints, sign does not change the physics.

## Stage 1: synthetic plant (known ground truth)

`uv run python scripts/run_synthetic.py --seed 0`: 4 training and 2 held-out trajectories of 8 s.

Latency: true 1 frame, **estimated 1 frame**.

| Parameter (all joints) | Nominal prior | Truth | Identified ÷ truth (per joint) |
|---|---|---|---|
| servo gain kp [N·m/rad] | 50 | 35 | 0.99, 1.01, 0.99, 1.03, 0.99 |
| armature [kg·m²] | 0.10 | 0.06 | 0.96, 1.03, 1.06, 0.99, 1.01 |
| friction loss [N·m] | 0.10 | 0.20 | 1.00, 1.01, 1.02, 1.02, 0.94 |
| joint damping [N·m·s/rad] | 0.10 | 0.18 | 0.59, 1.17, 0.69, 1.70, 0.85 |

Held-out tracking gap:

| | Rotation | Pitch | Elbow | Wrist_Pitch | Wrist_Roll | mean |
|---|---|---|---|---|---|---|
| RMSE before [mrad] | 63.6 | 40.7 | 35.6 | 20.6 | 28.2 | **37.7** |
| RMSE after [mrad] | 2.0 | 2.0 | 2.0 | 2.0 | 2.1 | **2.0** |
| lag before → after [ms] | 67 → 0 | 67 → 0 | 67 → 0 | 67 → 0 | 67 → 0 | |

The remaining 2.0 mrad equals the injected sensor noise (σ = 2 mrad): the identified model explains everything
except the noise.

![Stage 1 held-out trajectory](results/synthetic_tracking.png)

**What this shows.** kp, armature and friction come back within 6 %. Joint damping is only weakly identifiable
(0.59–1.70×): the servo's own velocity gain (kv ≈ 4.5 N·m·s/rad) dwarfs a joint damping of 0.18, so damping
barely changes the trajectory. A wrong damping value therefore costs almost nothing in tracking error. That
also means a damping number from a fit like this should not be trusted on its own.

## Stage 2: real SO-100 logs

`uv run python scripts/run_real.py`: train on episodes 0–7 (11.7–15.6 s each) and hold out 8–11 (12.1–12.9 s), 30 fps,
of `lerobot/svla_so100_pickplace`. Runtime is 19 min on an M2 (8 GB).

**Validation.** All 12 episodes pass the timing, NaN and range checks. Each one is flagged `unit_mismatch`:
the logs are in degrees, and the loader converts them before fitting. After conversion and calibration, every
episode is range-checked again in the model's frame (an out-of-range episode is dropped, never clamped); none
was, and 0 % of fitted samples fall outside the model's joint limits.

**Latency.** The logs show the arm trailing its commands by about 3 frames (100 ms). The delay screen still
picks **0 extra frames**, and that's correct. The nominal servo model trails its commands by 3–4 frames by
itself, because a kp = 50 servo on this arm takes about that long to respond. The 100 ms is servo response
time, not communication latency.

**Calibration.** The sign screen keeps all joints at +1. The next-best pattern (flipped Wrist_Pitch) costs
only 1.14× more, so that joint's sign is weakly determined; patterns with a flipped Pitch or Elbow cost 1.6–3.2×
more. The fitted offsets map the log's zero to the
model's zero for each joint.

Held-out tracking gap (episodes 8–11). "Before" is the nominal model with the starting (range-centring)
offsets already applied, so it measures the dynamics, not a raw calibration error. A naive baseline that
predicts the command from 3 frames earlier (the best lag on training data) scores **13.2 mrad**.

| | Rotation | Pitch | Elbow | Wrist_Pitch | Wrist_Roll | mean |
|---|---|---|---|---|---|---|
| RMSE before [mrad] | 6.2 | 7.7 | 16.3 | 4.7 | 4.2 | **7.8** |
| RMSE after [mrad] | 3.6 | 7.3 | 12.9 | 3.4 | 3.1 | **6.1** (−22 %) |
| max error before → after [mrad] | 23 → 19 | 34 → 34 | 39 → 33 | 12 → 10 | 19 → 15 | |

Identified servo gain kp [N·m/rad]: 58.8, 50.3, **36.8**, 56.0, 53.4 (prior 50). The elbow comes out softest.
That is an observation, not a tested cause: gravity load on the forearm is one candidate, but the fit also has
to absorb the elbow's deadband (below) into kp.

![Stage 2 held-out episode](results/real_tracking.png)

**What this shows.**
- The Menagerie model is already close for slow teleoperation, and well ahead of the delayed-command baseline: 7.8 mrad (0.45°) mean error, about 5 encoder
  ticks of the arm's 12-bit servos. Identification removes about a fifth of that, mostly on Rotation, the
  wrists and the elbow.
- The error left is concentrated on the **elbow at the holds**. The real arm stops short of its target
  (1.73 rad vs 1.70 at t ≈ 9.8 s in the plot), which looks like a servo deadband or stiction. A viscous plus
  Coulomb friction model only partly captures that. The next modelling step would be an explicit deadband in
  the servo model, not more parameter fitting.
- The fit stopped at its 200-evaluation cap (cost 0.049 → 0.031), so a longer run may close a little more.
  Measured on held-out episodes, the improvement is still real at the cap.

## Exact gradients through MJX

The fits above use forward differences in C MuJoCo, one Jacobian column per thread. Recent
sim-to-real work instead differentiates through the simulator. To test whether that helps here,
`--jac mjx` keeps the same optimiser (scipy's trust-region least squares, same bounds, same
200-evaluation cap) and swaps only the Jacobian for an exact one: forward-mode autodiff through
MJX (MuJoCo in JAX, float64). The MJX rollout matches the C rollout to 4e-16 rad
(`tests/test_mjx_jac.py`).

| | Jacobian | Final cost | Evaluations | Fit time (M2 CPU) | Held-out RMSE |
|---|---|---|---|---|---|
| Stage 1 (synthetic) | finite differences | 6.967e-4 | 26 | 14 s | 2.02 mrad |
| | exact (MJX) | 6.967e-4 | 130 | 1,463 s | 2.02 mrad |
| Stage 2 (real logs) | finite differences | 0.03122 | 200 (cap) | 655 s | 6.08 mrad |
| | exact (MJX) | 0.03123 | 200 (cap) | 14,360 s | 6.08 mrad |

**What this shows.**
- Exact gradients buy nothing on this problem. Both Jacobians reach the same cost and the same
  held-out error, and MJX on a laptop CPU is 22–100× slower than threaded finite differences on
  a model this small (5 joints, a 21 ms rollout).
- On the synthetic arm, where the truth is known, the two fits reach the same cost with different
  parameters. With the exact Jacobian, Rotation damping lands at 0.14× truth and Wrist_Roll at
  5.6× damping and 1.17× kp; finite differences gave 0.59× and 0.85×. The cost is flat along
  those directions, which is the weak identifiability of damping from Stage 1, now seen with two
  different solvers.
- On the real logs the two fits agree to within 2 % on every parameter; the fitted offsets differ
  by up to 6.7 mrad (elbow) at identical error, another flat direction.
- Better gradients do not fix an identifiability problem. Richer excitation would (larger,
  faster joint motion where damping matters), and so would an explicit elbow deadband.

## Mounting two arms on one table

Where should two SO-100s go for two-arm work? `scripts/run_bimanual.py` samples 160,000 random arm poses
(5 s), places two copies on a table facing the same way, and sweeps the gap between the bases (0.15 to 0.70 m)
and the toe-in, how far each arm is turned toward the middle (0 to 30°). For each mounting it measures, at
table-top height (tool 0 to 10 cm above the base plane):

- **both:** share of a 60 x 30 cm work area in front of the arms that both arms can reach
- **either:** share that at least one arm can reach
- **touch:** how often the two arms collide, over 400 random pose pairs with both tools inside the work area,
  checked in a two-arm MuJoCo scene built with `MjSpec.attach`

![mounting sweep](results/bimanual/mounting_sweep.png)

| gap | toe-in | both | either | touch |
|---:|---:|---:|---:|---:|
| 0.20 m | 0° | 0.92 | 1.00 | 0.38 |
| 0.30 m | 0° | 0.81 | 1.00 | 0.23 |
| 0.40 m | 0° | 0.65 | 1.00 | 0.11 |
| **0.45 m** | **20°** | **0.61** | **1.00** | **0.10** |
| 0.50 m | 0° | 0.48 | 1.00 | 0.07 |
| 0.60 m | 0° | 0.32 | 1.00 | 0.04 |

Moving the arms closer always adds shared reach, so shared reach alone points to "as close as possible". The
limit is collisions. The pick is the mounting with the most shared reach whose touch rate is at most 10 %:
**0.45 m apart with 20° toe-in**. With 400 pairs the touch rate is good to about ±3 points, so read the answer
as "0.40 to 0.50 m, angled slightly inward". A 20° toe-in adds 2 to 6 points of shared reach, depending on the gap.

Two pitfalls showed up while building this. With 4,000 samples, most 2 cm table cells got no sample and
shared reach read 14 % instead of 92 %; coverage stops changing at about 160,000. And the first objective
(maximise shared area) picked the closest, most angled mounting in the grid, because nothing penalised
collisions.

Not modelled: the gripper's opening, payload, cables, and which poses a real task needs (random pose pairs
overstate collisions for coordinated motions and understate them for handovers).

## Limitations

- Stage 1's "real" arm is a model, so it can't show model-structure error. Stage 2 can, but only on
  free-space-ish teleop motion, and pick-and-place logs include grasp and table contact that the contact-free
  model ignores.
- The servo is modelled as MuJoCo's position actuator (kp, fixed kv, ±3.5 N·m). The real STS3215 has its own
  firmware PID, current limits and backlash, which this model can only absorb into its parameters.
- Damping is weakly identifiable here (see Stage 1). Armature and friction are well identified only when the
  excitation stays out of servo saturation.
- One random seed per stage, and no uncertainty estimate on the identified parameters.

## Reproduce

```bash
uv sync
uv run pytest -q                          # 48 tests, ~3 min on an M2
uv run ruff check . && uv run mypy        # lint and types; CI runs both plus the tests
uv run python scripts/run_synthetic.py --seed 0
uv run python scripts/run_real.py         # downloads < 1 MB of parquet from the Hub
uv run python scripts/run_synthetic.py --seed 0 --jac mjx --out results/mjx/synthetic.json  # ~25 min
uv run python scripts/run_real.py --jac mjx --out results/mjx/real.json                     # ~4 h on an M2
uv run python scripts/run_bimanual.py     # two-arm mounting sweep, ~45 s
```

Outputs land in `results/` as JSON (full config, parameters, before/after gap) and PNG.

## Layout

```
assets/trs_so_arm100/   vendored MuJoCo Menagerie model (Apache-2.0)
src/so100sysid/         model + params, excitation, rollout, plant, identify, gap, LeRobot loader, plot, bimanual
scripts/                run_synthetic.py (Stage 1), run_real.py (Stage 2), run_bimanual.py (mounting study)
docs/data-notes.md      what the real dataset looks like
```
