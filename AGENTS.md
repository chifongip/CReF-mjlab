# CReF-mjlab

Reproduction of **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** (`docs/2603.29452v1.pdf`) on the Unitree G1 in MJLab. Start with [README.md](README.md) for setup and workflows, [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) for the paper-to-code and RL task specification, and [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) for G1 reward tuning and stability bounds.

## Project Rules

- Keep all changes and assets inside this repository; do not modify `../mjlab` or sibling repositories.
- Always run commands inside the repository `uv` environment (`uv run ...`).
- Stay consistent with the paper and the documented G1-specific design choices. If a departure from the paper or documented defaults is needed, document it and confirm first.
- Follow the repository code style configured in [pyproject.toml](pyproject.toml).

## Reward and MDP Modification Guardrails

- Before proposing or editing any reward weight, kernel, or command parameter, read [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) and explicitly verify all documented stability bounds (e.g., `w_fh < 0.45 * |w_air|` so rapid flat-ground touchdowns cannot net positive reward).
- Mathematically check worst-case exploit regimes before changing rewards or commands: flat-pad micro-shuffling, flat-pad circling / `180°` whip-turns (noting `lin_vel_tracking` is body-frame and `exp(-e_w^2 / sigma)` saturates at `0`), one-leg hovering, and stalling. Confirm obstacle traversal remains strictly more rewarding than staying on the central flat pad.
- Explicitly verify edge cases across all 4 operating regimes before changing rewards, terminations, or commands:
  1. Zero-velocity standing (`||u_cmd|| < 0.1`): never grant unconditional standing reward without checking both feet in contact.
  2. In-place yaw turning (`vx = 0`, `|wz| >= 0.3`): check sensitivity to swing/velocity penalties (`joint_vel`, `action_rate`) since `foothold_placement` and `stalled` do not assist turning.
  3. Flat straight & curved walking (`is_heading_env = False`): gate heading-lock rewards/terminations and non-climbing `same_step` penalties so curved turns are not falsely penalized.
  4. Terrain-specific terms (e.g., `climb_same_step`, `climb_bonus_scale`): gate to the exact target terrain type so new or adjacent terrains are not falsely triggered.
- Separate geometric/logic bug fixes (e.g., sensor or foothold gating) from reward-weight rescaling instead of bundling them into a single unvalidated change.
- Whenever model architecture, observation/action dimensions, or velocity command ranges change, audit and update downstream scripts (`scripts/export_onnx.py`, `scripts/check_sim2sim.py`, `scripts/eval_traversal.py`, `scripts/play.py`) in the same change.

## Validation and Commits

- Verify code changes with `uv run --no-sync ruff check src tests scripts` and targeted pytest runs prefixed with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (for example, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --no-sync pytest -v tests/<test_file>.py`) to avoid broken host ROS `pytest11` plugins; reserve full `pytest -v` for broad/cross-cutting changes or when explicitly requested.
- Run bounded local smoke tests to validate training changes; run full-scale training only on explicit request.
- Update [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) (and [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) for gait/reward tuning) whenever task, simulation, reward, terrain, or model settings change.
- Remove temporary `logs/` and scratch outputs before committing.
