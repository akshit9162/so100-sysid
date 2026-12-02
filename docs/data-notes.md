# Data notes: lerobot/svla_so100_pickplace

Inspected 2026-12-02.

- LeRobot dataset format **v3.0**: all 50 episodes live in `data/chunk-000/file-000.parquet`
  (19 631 frames), split by the `episode_index` column. No per-episode files.
- `fps` = 30. Every episode has dt = 1/30 s with no jitter beyond 25 % of a frame.
- `observation.state` and `action`: float32 × 6, names
  `main_shoulder_pan, main_shoulder_lift, main_elbow_flex, main_wrist_flex, main_wrist_roll, main_gripper`.
  These map in order to the MuJoCo joints `Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw`.
- Units: **degrees** for the 5 arm joints (observed range −89.8 … 123.6), gripper 0 … 35.
- Measured state lags the commanded action by about **3 frames (~100 ms)**
  (mean |state[t+3] − action[t]| ≤ 1.1°, the smallest over lags 0–5).
- Calibration zero of the real arm differs from the MuJoCo model's zero; offsets are fitted (Task 6).
