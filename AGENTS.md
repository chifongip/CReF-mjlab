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
- Separate geometric/logic bug fixes (e.g., sensor or foothold gating) from reward-weight rescaling instead of bundling them into a single unvalidated change.

## Validation and Commits

- Verify code changes with `uv run ruff check src tests scripts` and targeted `uv run pytest` runs covering the affected modules (for example, `uv run pytest -v tests/<test_file>.py`); reserve full `uv run pytest -v` for broad/cross-cutting changes or when explicitly requested.
- Run bounded local smoke tests to validate training changes; run full-scale training only on explicit request.
- Update [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) (and [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md) for gait/reward tuning) whenever task, simulation, reward, terrain, or model settings change.
- Remove temporary `logs/` and scratch outputs before committing.
