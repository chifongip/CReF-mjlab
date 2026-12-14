---
name: cref-training-diagnostics
description: >-
  Guide lightweight, symptom-driven diagnosis of CReF-mjlab Unitree G1 RL training
  runs from TensorBoard logs and closed-loop rollouts (including remote SFTP log
  paths). Use whenever the user provides a training run directory or asks to
  evaluate training progress, gait regressions, or reward behavior.
---

# CReF-mjlab Training Diagnostics

Diagnose training runs by matching investigation depth to the user's question rather than running an exhaustive checklist every time.

## 1. Anchor Provenance First

Before interpreting metrics or behavior, verify what actually changed in the run (`params/env.yaml`, `params/agent.yaml`, `git/*.diff`) relative to the closest prior baseline in the same `cref_g1/` directory. Separating config deltas from training dynamics prevents chasing false leads.

## 2. Choose the Minimal Diagnostic Lens

Pick only the lens(es) needed to answer the question:

- **Training health, convergence, or curriculum questions** → inspect `events.out.tfevents.*` via `EventAccumulator` at **matched iterations** against a baseline (never compare an early run directly to a converged 20k run). Discover available scalar tags dynamically instead of assuming fixed tag names.
- **Specific gait, kinematic, or control symptoms** (e.g., joint oscillation, straight-knee walking, asymmetry, turning or transition defects) → TensorBoard averages hide phase-level mechanics; run a focused closed-loop rollout (`make_eval_env_and_actor` in scratch) on the affected regime(s) to inspect joint/action/torque traces and per-term reward decomposition.
- **Remote SFTP paths** (e.g., `/run/user/.../gvfs/...`) → copy only the needed checkpoint(s) into scratch before running rollouts so repeated probes stay fast and local.

## 3. Isolate Mechanism Before Proposing Fixes

- Confirm the symptom quantitatively first, then determine *why* the policy prefers it: reward net-balance incentive, physical/kinematic coupling, command distribution, or a logic/sensor bug.
- Explicitly test and rule out plausible alternative suspects with data before recommending changes.

## 4. Verify Changes Against Guardrails

Before proposing any MDP, reward, or command adjustment, apply the guardrails in `AGENTS.md` and `docs/G1_GAIT_HYPERPARAMETERS.md`: verify system reward net balance (`R(intended) > R(degenerate)`), static vs. dynamic equilibrium, and impact across the 4 operating regimes, preferring consolidated fixes over single-symptom patches.
