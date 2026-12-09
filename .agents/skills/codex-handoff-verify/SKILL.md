---
name: codex-handoff-verify
description: >-
  Use this skill when the user wants to delegate an approved RL code/config change
  to Codex, review and verify Codex's completed modifications, update EXPERIMENTS.md
  with simulation/real-robot findings and rationale, or summarize staged changes
  for a clean git commit.
---

# Codex Handoff, Verification & Ledger Sync

Coordinate the "design here -> implement in Codex -> audit & record here" loop with minimal token overhead and strict verification of physics, discretization, and git cleanliness.

## Phase 1: Generate an Unambiguous Codex Work Order

When the user approves a plan and wants Codex to implement it, do **not** edit files directly. Output a self-contained, copy-pasteable Markdown prompt for Codex containing:

0. **Anti-Bloat / Quota Guard (Mandatory)**: Keep each Codex work order focused on **one small incremental goal** (ideally 1–2 files, <= ~250 lines). Split multi-feature requests (e.g., MVP migration, new scenario, optional power probe) into separate short work orders run in fresh Codex sessions. Never ask Codex to write brittle parsers for free-form Markdown prose (compare red lines during review or pass structured constants instead).
1. **Workspace Hygiene**: Explicitly state whether existing uncommitted edits in `legged_gym/legged_gym/envs/minich/minich_config.py` (or other files) should be discarded (`git checkout -- <file>`) or preserved, and forbid touching unrelated files.
2. **Exact Code Specification**:
   - File paths and exact configuration field names.
   - Complete mathematical behavior and edge cases: initialization, per-env `reset(ids)`, `cancel` / disabled steps (must not create reward exploits), positive vs. negative score handling, invalid-value checks, and backward compatibility when new config attributes are omitted or zeroed.
3. **Exact Config Values**: List every modified `scales` entry and non-weight reward parameter relative to clean `HEAD`, keeping `resume = False` explicit when starting from scratch.
4. **Unit Test & Verification Scope**: Specify exact edge-case assertions to add and the `gym4` `unittest` command to run.
5. **Clear Boundary**: Instruct Codex **not** to start training; only report `git diff` summary and test pass results.

## Phase 2: Minimal-Cost Code & Config Audit

When the user reports that Codex has finished:

1. Run a single lightweight command to inspect both unstaged and staged changes:
   - `git status -s`
   - `git diff` (or `git diff --cached` if already staged) on touched source, config, and test files.
2. Execute the **4-Point Audit Checklist**:
   - **Spec Fidelity**: Every weight, threshold, and boolean matches the approved plan; no stray dirty config values remain.
   - **Discretization & Geometry Traps**: Verify spatial/temporal parameters against real simulator grids — e.g., `height_points` spacing (`0.10 m`, where `0.25 m` silently equals `0.20 m`), control `dt = 0.02 s`, and substep `0.005 s`. Flag any misleading no-op values.
   - **Logic & Off-by-One Audit**: Trace timer updates, `reset(ids)`, `cancel`, clamping, and positive/negative reward branches step by step to ensure no off-by-one bug or new exploit.
   - **Tests & Clean Commit Readiness**: Confirm new tests genuinely assert the intended invariant (not weakened legacy tests), run targeted `unittest` if any fix is made here, and warn about unrelated modified/untracked files so `reward_weights.json` records a clean commit snapshot (`tracked_changed_count: 0`).

## Phase 3: Sync `EXPERIMENTS.md` & Commit Summary

When asked to update the experiment ledger or summarize the commit:

1. Read `EXPERIMENTS.md` and keep all three sections consistent:
   - **Section 1 (Core Anchor Weights)**: Add/update model rows with paths, commits, concise sim & real-robot summaries, and status (`当前强基线`, `已复盘（不续训）`, `暂缓`, `准备训练`).
   - **Section 2 (Scheme Comparison Matrix)**: Add new scheme column and any new mechanism rows, plus pitfall notes explaining discovered loopholes or grid constraints.
   - **Section 3 (Reverse-Chronological Log)**: Record new `[待训练]` design rationale, 1000-iter screening red lines, and next-round probes; record completed run's quantitative sim metrics, real-robot observations, root-cause conclusions, and evaluation log path.
2. If files were already staged in git before `EXPERIMENTS.md` was updated, explicitly remind the user to run `git add EXPERIMENTS.md` before committing.
3. Provide a concise, structured Chinese Git commit message (1-line summary + bullet list of key changes).
