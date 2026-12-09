# HIMLoco Mini Cheetah Agent Guidelines

Shared repository conventions for both Codex (implementation, tests, simulation collection) and Antigravity (diagnosis, design, code review).

## Environment & Execution
- **Python environment**: Always use `/opt/miniconda3/envs/gym4/bin/python`.
- **Headless GPU playback**: Use `--headless --sim_device cuda:0 --rl_device cuda:0 --seed 1` (GPU PhysX, noise and domain randomization off, 50 Hz control / 200 Hz physics substeps).
- **No unrequested training**: Never start formal RL training unless explicitly asked by the user.
- **GPU contention guard**: Before running any GPU PhysX playback or evaluation script, verify whether a training run is currently occupying the GPU (`nvidia-smi` or user confirmation). While training is active, only run CPU/offline aggregation, unit tests that do not require GPU training memory, or code edits.

## Code & Config Discipline
- **Reward / config edits**: After modifying `legged_gym/legged_gym/envs/minich/minich_config.py`, `legged_robot.py`, or any `legged_gym/legged_gym/utils/*.py` reward helper, always run the matching unit tests under `legged_gym/legged_gym/tests/`.
- **Discretization check**: When editing terrain sampling windows (`orientation_window_*`, `base_height_corner_*`, etc.), verify the actual selected grid points against `height_points` spacing (`0.10 m` in X/Y) and timing against `dt = 0.02 s` (substep `0.005 s`) so config numbers are never silent no-ops.
- **Clean snapshots**: Do not leave unrelated dirty edits in `minich_config.py`; report concise `git status` / `git diff` summaries and test pass results.

## Experiment Ledger & Output Hygiene
- **Single source of truth**: Track anchor weights, reward/mechanism tables, simulation/real-robot results, 1000-iter screening red lines, and round-specific probes in `EXPERIMENTS.md`.
- **Compact summaries**: Never paste raw Isaac Gym / MLP architecture logs or full frame dumps into evaluation summaries. Keep `summary.md` directly readable as a single file (top overview + red lines + probes; bottom full compact tables), while raw `.npz`, `.csv`, `.json` files stay in the same `legged_gym/logs/policy_eval_*` directory.

## Workspace Skills Index
- **Data collection (Codex)**: `.agents/skills/policy-eval-collect/SKILL.md` — run standardized paired evaluation (`eval_minich_suite.py`) and output a verified single-file `summary.md`.
- **Policy diagnosis (Antigravity)**: `.agents/skills/policy-eval-review/SKILL.md` — triage summary completeness, diagnose policy behavior/loopholes, and design the next round.
- **Handoff & audit (Antigravity)**: `.agents/skills/codex-handoff-verify/SKILL.md` — draft Codex work orders, audit diffs, sync `EXPERIMENTS.md`, and draft commit messages.
