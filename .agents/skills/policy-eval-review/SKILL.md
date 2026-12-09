---
name: policy-eval-review
description: >-
  Use this skill when the user shares a Codex-collected policy evaluation summary
  (such as summary.md, trials.csv, training.json, or supplemental summaries) to
  check data sufficiency, diagnose a newly trained Mini Cheetah RL policy against
  baselines, identify reward loopholes or sim-to-real issues, and design the next
  training round with 1000-iteration screening red lines.
---

# Mini Cheetah Policy Evaluation & Review

Perform quota-efficient, evidence-backed diagnosis of newly trained Mini Cheetah locomotion policies by delegating heavy simulation and log aggregation to Codex while focusing this session on triage, physical/RL root-cause analysis, and next-round experimental design.

## Operating Principles

- **Zero-Sim First**: Do not run heavy Isaac Gym rollouts or dump large raw logs when Codex handles data collection. Read only compact summaries and targeted code snippets.
- **Verify Formulas, Never Guess**: Before attributing a failure or loophole to a reward term, read its exact implementation in `legged_gym/legged_gym/envs/base/legged_robot.py`, `legged_gym/legged_gym/envs/minich/minich_config.py`, or `legged_gym/legged_gym/utils/*.py`.
- **Two-Layer Data Contract**: Evaluate every new policy using a stable **Fixed Core Panel** (for cross-version comparability) plus **Round-Specific Probes** (tailored to the latest code/weight changes).

## Step 1: Data Sufficiency Triage

Read the user-provided single-file `summary.md` (which should contain a top overview with paired tables, early-stop red lines, and round-specific probes, plus a bottom section with full compact `rew_*` and failure-keyframe tables). Only open companion files (`validation.json`, `trials.csv`, `training.json`, `weights.json`, `failure_frames.csv`, `definitions.md`) if `summary.md` omits a detail or `validation.json` reports a mismatch. Also read the relevant model/scheme entry in `EXPERIMENTS.md`.

First confirm `validation.json` completeness (locked checkpoint SHA-256, paired offsets, expected scenarios, required fields, failure-slice count) so "model hit a red line" is never confused with "incomplete collection".

Check coverage against the **Two-Layer Data Contract**:

### Layer 1 — Fixed Core Panel (Required Every Round)
1. **Reproducibility & Exact Diff**: Locked checkpoint path & SHA-256, `git commit`, resume lineage, and exact weight + non-weight config differences against the strong baseline (e.g., `Dec04_14-33-11/model_2000.pt`).
2. **Matched-Stage Training Trends & Full Reward Breakdown**: 50-iter mean scalars comparing reached stages fairly (e.g., at 1000 iters compare `N500 / N1000` vs `D1000` + target `D2000`; at 2000 iters compare `N1000 / N1500 / N2000` vs `D2000`): curriculum levels (`long_stairs`, `stairs_down`), `long_stairs_success`, `clipped_fraction`, `mean_noise_std`, and **all active `rew_*` terms**.
3. **Paired Stair Playback Matrix** (20-step 15 cm narrow stairs × `8 / 12 cm` × `0.4 / 1.0 m/s` × 3 paired start offsets):
   - **Pass & Tracking**: first-step / in-lane top / any-lane top, `max_x`, `top_s`, `vx_rmse`.
   - **Posture & Geometry**: flat standing height & pitch, pre-riser min body height & front-hip clearance, **per-foot (`foot_x < 0.50 m`)** left/right front sole peaks, transition-window (`x ∈ [0.45, 0.60]`) actual/target pitch and front/rear hip clearance.
   - **Drift & Yaw**: `max_y_drift`, aligned-time yaw mean/peak/final, and **heading vs lateral displacement decomposition**.
   - **Compliance & Impact**: `Fz95`, `|Fx|` P95 & peak, `wx / wy` RMS, `qErrMax`.
   - **Failure Keyframes**: 6 frames per non-in-lane-top trial including `t, x, y, yaw, roll, pitch, target, vx, vy, fhip, rhip, Fz, Fx`.

### Layer 2 — Round-Specific Probes (1–2 Targeted Items)
Check the latest `[待训练]` entry in `EXPERIMENTS.md` for probes tied to the previous round's edits, for example:
- Contact-force compliance rounds: `rew_foot_vertical_force`, 200 Hz substep exceedance/peak `Fz`, `swing_peak_height` cadence, and **front-facing 12 cm downstairs** stability.
- Energy-reduction rounds: playback `torques / dof_vel / actions` for mechanical power (W), thermal proxy $\sum \tau^2$, and calf torque saturation.

### Triage Output
If the user asks whether data is sufficient, classify any gaps explicitly into:
- **Zero-sim offline extraction** (already stored in `samples.npz`, TensorBoard, or git diff — fast for Codex to extract), vs.
- **Requires extra simulation** (only needed if evaluating unsampled fields/scenarios).
State clearly whether current data is already enough for a first-pass analysis, and offer both options.

## Step 2: Root-Cause & Loophole Diagnosis

Once data is ready, structure the diagnosis around causal chains rather than listing raw numbers:

1. **Verdict Table**: Contrast new model (`N`) vs strong baseline (`D`) across pass rate, posture/clearance, yaw drift, impact (`Fz95`, `|Fx|`), wobble (`wx/wy`), and energy.
2. **RL Loophole Audit**: Explicitly check for known failure modes:
   - Event-based cadence farming (e.g., `rew_swing_peak_height` inflating via low crouch + high frequency).
   - Height stiffness collapse (weak `base_height` or wide bidirectional `corner_relax` destroying suspension stroke and front-hip margin).
   - Deadband exploitation & target whip (large `orientation_deadband_deg` enabling static nose-up bias; overly small `orientation_filter_tau` spiking `wy`).
   - L/R gait asymmetry + weakened `raibert_heuristic` driving cumulative yaw drift under blind proprioceptive observations.
   - Kinematic smoothness over-tightening (`action_rate / dof_acc`) stiffening contact transitions and raising `Fz / |Fx|` instead of lowering them.
3. **Keep vs. Revert Decision**: Separate changes that demonstrably helped from those that caused regressions. Decide explicitly whether to **resume** or **train from scratch** (never resume from a low-`noise_std` policy stuck in a bad local optimum).

## Step 3: Next-Round Design & Early-Stop Contract

Deliver a concrete proposal containing:
1. **Parameter Comparison Table**: Baseline (`D`) vs Latest (`N`) vs Proposed Next Round (both `scales` and non-weight parameters), flagging any uncommitted dirty edits in `minich_config.py`.
2. **1000-Iteration Early-Stop Red Lines**: Quantitative pass/abort thresholds (standing height/pitch, key `rew_*` bounds, `1.0 m/s` yaw drift limit, impact/wobble direction vs baseline, curriculum level).
3. **Next-Round Probes**: 1–2 specific metrics to add to the next evaluation summary.
4. Ask whether the user wants to hand off implementation to Codex (activating `codex-handoff-verify`) or apply edits directly.
