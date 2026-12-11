---
name: cref-training-diagnostics
description: >-
  Diagnose CReF-mjlab Unitree G1 RL training runs from TensorBoard event logs
  (including remote SFTP log paths), compare matched iteration checkpoints against
  a baseline run, and map metric regressions to known G1 locomotion failure modes.
  Use this skill whenever the user provides a training run directory or asks to
  evaluate training progress, gait regressions, or reward curves.
---

# CReF-mjlab Training Diagnostics

Follow this procedure when analyzing a CReF-mjlab training run directory (e.g.,
`logs/rsl_rl/cref_g1/<timestamp>_full/` or a remote GVFS/SFTP mount).

## Step 1: Verify Run Provenance & Config

1. Check `params/env.yaml` and `params/agent.yaml` (and `git/` diff if present)
   inside the run directory to confirm exact reward weights, terrain grid, and
   command settings before drawing conclusions.
2. Identify the closest previous baseline run in the same parent `cref_g1/`
   directory for side-by-side comparison.

## Step 2: Extract Matched-Iteration TensorBoard Metrics

Always compare runs at **matched iterations** (e.g., `500`, `2000`, `5000`,
`10000`, and latest common step) — never compare an early checkpoint directly
against a converged 20k run.

Run a read-only Python snippet via `uv run --no-sync python -c "..."` using
`tensorboard.backend.event_processing.event_accumulator.EventAccumulator` on
`events.out.tfevents.*` to extract:

- **Progression & PPO Health**:
  - `Train/mean_reward`, `Train/mean_episode_length`
  - `Loss/value`, `Policy/mean_noise_std`
  - `Metrics/terrain_levels/max_level_frac`, per-terrain `terrain_level_*`
- **Velocity Tracking & Gait Quality**:
  - `Episode_Reward/lin_vel_tracking`, `Episode_Reward/ang_vel_tracking`
  - `Metrics/base_velocity/error_vel_xy`, `Metrics/base_velocity/error_vel_yaw`
  - `Episode_Reward/feet_contact`, `Episode_Reward/feet_air_time`, `Episode_Reward/foot_slip`
  - `Episode_Reward/feet_swing_clearance`, `Episode_Reward/foothold_placement`
  - `Episode_Reward/same_step`, `Episode_Reward/foot_edge_contact`, `Episode_Reward/joint_vel`
  - `Metrics/base_height`
- **Terminations**:
  - `Episode_Termination/bad_orientation`, `Episode_Termination/climb_same_step`
  - `Episode_Termination/heading_deviation`, `Episode_Termination/stalled`
  - `Episode_Termination/time_out`

## Step 3: Map Deltas to Known G1 Failure Signatures

| Symptom / Metric Delta | Likely Root Cause | Where to Check |
| :--- | :--- | :--- |
| Early freeze (`mean_reward` flat ~20–30 through iter `2000`) | Over-penalized flat/initial motion (e.g., `joint_vel` too large on flat) | `g1_cref_env_cfg.py` (`joint_vel`, `action_rate`) |
| `ang_vel_tracking` drops + `error_vel_yaw` rises + `foot_slip` worsens + `feet_contact` drops | In-place yaw turn (`vx = 0`) foot-gluing / suppressed foot lift | `joint_vel` flat scaling, `FeetContactReward`, `FeetSwingClearanceReward` |
| Micro-stepping at `||u_cmd|| < 0.1` | Standing branch granting reward without requiring `both_contact == 2` | `rewards.py` (`FeetContactReward`) |
| Excessive flat-ground high-stepping | Missing or mis-gated flat clearance upper bound / 0% flat terrain | `rewards.py` (`FeetSwingClearanceReward`), `terrains/config.py` |
| `climb_same_step > 0` or stair curriculum stalled | Same-step climbing exploit or false trigger on non-stair terrain | `terminations.py` (`ClimbSameStepTermination`), `rewards.py` (`SameStepPenalty`) |
| `heading_deviation` spikes on flat curved turns | `is_heading_env` not gating heading termination / `cos_gate` | `commands.py`, `terminations.py`, `rewards.py` |

## Step 4: Guardrail Check Before Proposing Fixes

Before recommending any reward or command change based on the diagnosis:
1. Read `docs/G1_GAIT_HYPERPARAMETERS.md` and verify all stability bounds.
2. Check all 4 operating regimes (0-vel standing, in-place yaw turning, flat straight/curved walking, and obstacle traversal).
3. Keep geometric/logic bug fixes separate from reward-weight rescaling.
