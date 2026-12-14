# CReF-mjlab

Reproduction of **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** (`docs/2603.29452v1.pdf`) on the Unitree G1 in MJLab. Start with [README.md](README.md) for setup and workflows, [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) for the paper-to-code and RL task specification, and [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) for G1 reward tuning and stability bounds.

## Project Rules

- Keep all changes and assets inside this repository; do not modify `../mjlab` or sibling repositories.
- Always run commands inside the repository `uv` environment (`uv run ...`).
- Stay consistent with the paper and the documented G1-specific design choices. If a departure from the paper or documented defaults is needed, document it and confirm first.
- Follow the repository code style configured in [pyproject.toml](pyproject.toml).

## Diagnosis and Engineering Principles

- **Evidence before edits**: When diagnosing a regression or unexpected behavior, confirm its existence and mechanism with quantitative data (matched-iteration TensorBoard trends, closed-loop rollouts, joint/action/torque traces, or per-term reward decomposition) and explicitly rule out competing hypotheses before proposing fixes.
- **Consolidate over whack-a-mole patching**: Before adding a new narrow penalty or symptom-specific rule, check whether an underlying conflict or missing holistic prior is driving the symptom. Prefer replacing or simplifying redundant terms over accumulating overlapping patches.
- **System balance over isolated tuning**: Every constraint or regularizer acts against driving terms in the same objective. Whenever adding, rescaling, or porting a mechanism from another codebase, audit its paired driving/omitted terms and effective stacked stiffness in CReF's reward scale rather than evaluating the term in isolation.
- **Static vs. dynamic equilibrium**: Do not equate static reference alignment (e.g., nominal `q0` FK) with dynamic operating equilibria. Check cyclic kinematics, unilateral offsets around `q0`, mode-transition boundaries, and phase-switch dynamics (such as stance-to-swing torque unloading).

## Reward and MDP Modification Guardrails

- Before proposing or editing any reward weight, kernel, or command parameter, read [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) and explicitly verify all documented stability bounds (e.g., `w_fh < |w_air| * T_0` on both obstacles and flat ground).
- **Adversarial equilibrium check**: Think as the optimizer and actively search for the cheapest physically feasible shortcut that satisfies all hard gates — not just previously seen exploits (micro-shuffling, flat-pad circling / `180°` whip-turns, one-leg hovering, stalling), but also *new* degenerate equilibria (e.g., mechanical-stop straight-leg walking, offloading motion into unconstrained DoFs, or mode-boundary farming). Quantitatively verify `R(intended) > R(degenerate)` in a side-by-side reward balance check, and confirm obstacle traversal remains strictly more rewarding than staying on the central flat pad.
- Explicitly verify edge cases across all 4 operating regimes before changing rewards, terminations, or commands:
  1. Zero-velocity standing (`||u_cmd|| < 0.1`): never grant unconditional standing reward without checking both feet in contact.
  2. In-place yaw turning (`vx = 0`, `|wz| >= 0.3`): check sensitivity to swing/velocity/posture penalties since `foothold_placement` and `stalled` do not assist turning.
  3. Flat straight & curved walking (`is_heading_env = False`): gate heading-lock rewards/terminations and non-climbing `same_step` penalties so curved turns are not falsely penalized.
  4. Terrain-specific terms (e.g., `climb_same_step`, `climb_bonus_scale`, `is_flat` switching): gate to the exact target terrain type and check transition continuity so adjacent terrains are not falsely triggered.
- Separate geometric/logic bug fixes (e.g., sensor or foothold gating) from reward-weight rescaling instead of bundling them into a single unvalidated change.
- Whenever model architecture, observation/action dimensions, or velocity command ranges change, audit and update downstream scripts (`scripts/export_onnx.py`, `scripts/check_sim2sim.py`, `scripts/sim2sim_auto_course.py`, `scripts/eval_traversal.py`) in the same change.

## Validation and Commits

- Verify code changes with `uv run --no-sync ruff check src tests scripts` and targeted pytest runs prefixed with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (for example, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --no-sync pytest -v tests/<test_file>.py`) to avoid broken host ROS `pytest11` plugins; reserve full `pytest -v` for broad/cross-cutting changes or when explicitly requested.
- Run bounded local smoke tests to validate training changes; run full-scale training only on explicit request.
- Update [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) (and [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) for gait/reward tuning) whenever task, simulation, reward, terrain, or model settings change.
- Remove temporary `logs/` and scratch outputs before committing.
