---
name: policy-eval-collect
description: >-
  For data-collection agents (primarily Codex) when asked to evaluate a Mini Cheetah
  policy against a baseline (e.g., "按 policy-eval-collect 评估最新模型，对照 Dec04")
  and produce a verified single-file summary.md for Antigravity review. Analysis agents
  should NOT auto-trigger this skill to run GPU rollouts unless explicitly asked to
  collect data locally.
---

# Mini Cheetah Policy Evaluation Collection

Execute paired Mini Cheetah policy evaluation via `legged_gym/legged_gym/scripts/eval_minich_suite.py` (or existing sample directories in offline mode), verify data completeness, and output a single self-contained `summary.md` ready for immediate diagnosis by `policy-eval-review`.

## Alias & Checkpoint Resolution

1. **Named baseline aliases**:
   - `Dec04` -> `legged_gym/logs/rough_minich/Dec04_14-33-11_smoke_minich/model_2000.pt`
   - `Oct23` -> `legged_gym/logs/rough_minich/Oct23_19-43-17_smoke_minich/model_500.pt`
2. **Locking "最新" (latest) at start**:
   - Resolve `"最新"` once at evaluation startup to a concrete `<run_dir>/model_<iter>.pt` path and compute its SHA-256 immediately.
   - Use that exact frozen checkpoint path and verify its SHA-256 across every scenario in the run so ongoing background training writing newer checkpoints cannot contaminate the suite.
3. **Matched experiment entry**:
   - Match the evaluated model's commit / run / config against `EXPERIMENTS.md` (do not blindly assume the topmost entry if evaluating an older or parallel run) to load its **1000-iter early-stop red lines** and **round-specific probes**.

## GPU Safety Check

- Check whether GPU training is actively running before launching PhysX rollouts.
- If re-aggregating from existing `samples.npz` / TensorBoard / git snapshots, run strictly in **offline mode** (CPU only, zero GPU memory).

## Output Structure: Single-File `summary.md`

Save outputs under `legged_gym/logs/policy_eval_<YYYYMMDD_HHMM>_<tag>/` with `summary.md`, `validation.json`, `trials.csv`, `failure_frames.csv`, `training.json`, `weights.json`, and per-group `samples.npz` + `metadata.json`.

Keep `summary.md` organized in **two clean sections** so the reviewer only needs to read **one file**:

### Top Half — Executive Overview (~60 lines / ~3 KB target)
1. **Identity & Exact Config Diff**: Frozen checkpoint paths, SHA-256 prefixes, `git commit` + clean/dirty state, resume lineage, and exact diffs vs. baseline for **both** reward weights (pre-`dt`) and non-weight parameters (e.g., `base_height_corner_relax`, `orientation_*`, `swing_peak_height_*`, `foot_vertical_force_*`).
2. **Early-Stop Red Lines Verdict** (when applicable, e.g., at 1000 iters): Table of each red line from `EXPERIMENTS.md` vs. actual measured value and PASS/WARN/FAIL status.
3. **Paired Stair Playback Summary Table**: 20-step 15 cm narrow stairs × `8 / 12 cm` × `0.4 / 1.0 m/s` × 3 paired start offsets (`0 / ±0.06 m`), reporting medians across offsets:
   - `first / laneTop / anyTop (/3)`, `max_x`, `top_s`, `vx_rmse`
   - flat standing height (cm) & pitch (deg), pre-riser min body height & front-hip clearance
   - **per-foot (`foot_x < 0.50 m`)** left/right front sole peak height
   - transition window (`x ∈ [0.45, 0.60]`) actual pitch, target pitch, front-hip & rear-hip clearance (mean/max)
   - `Fz95`, `|Fx|` P95 & peak, `wx / wy` RMS, `qErrMax`
4. **High-Speed (`1.0 m/s`) Yaw & Drift Decomposition**: Aligned-time `Δy`, yaw mean / abs-peak / final, and **heading vs. lateral displacement** decomposition.
5. **Round-Specific Probes** (as requested by `EXPERIMENTS.md` or CLI flags):
   - e.g., `rew_foot_vertical_force` & 200 Hz substep exceedance/peak `Fz`, `swing_peak_height` cadence/per-step stats, **front-facing 12 cm downstairs** scenario (`--downstairs`), or mechanical power/torque saturation (`--power`).

### Bottom Half — Full Compact Tables (Same File)
1. **Matched-Stage Training Scalars**: 50-iter arithmetic means comparing **reached stages only** (e.g., at 1000 iters compare `N500 / N1000` vs `D1000` and `D2000`; at 2000 iters compare `N1000 / N1500 / N2000` vs `D2000`) covering curriculum levels, `long_stairs_success`, `clipped_fraction`, `mean_noise_std`, and **all active `rew_*` terms**.
2. **Failure Keyframes**: 6 frames per non-in-lane-top trial (around furthest `x` before fall / lane exit / timeout) containing `t, x, y, yaw, roll, pitch, target, vx, vy, fhip, rhip, Fz, Fx`.

## Completeness Verification (`validation.json`)

Every run must write `validation.json` checking all of the following (and report any failure explicitly in `summary.md` so the reviewer can distinguish "model hit red line" from "incomplete collection"):
- Exact checkpoint path & SHA-256 match across every group.
- Identical paired start offsets (`0 / ±0.06 m`), mesh SHA-256, and physics/gain settings across models.
- All expected scenarios present (`s8`, `s12`, plus optional `down12` when requested).
- All required arrays/fields finite, non-empty, and prefix-verified (or offline-regression verified).
- Failure-slice count in `failure_frames.csv` matches `6 × (# of non-in-lane-top trials)`.

## Handoff Back to User

When finished, reply concisely with:
1. The exact absolute path to `summary.md`;
2. `validation.json` pass/fail status (confirming locked checkpoint SHA-256 and completeness);
3. Any red-line alerts noticed at a glance (leave deep causal diagnosis and tuning design to Antigravity).
