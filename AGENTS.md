# CReF-mjlab

Reproduction of **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** (`docs/2603.29452v1.pdf`) on the Unitree G1 in MJLab. Start with [README.md](README.md) for setup and workflows, [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the paper-to-code mapping, and [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) for the RL task and model specification.

## Project Rules

- Keep all changes and assets inside this repository; do not modify `../mjlab` or sibling repositories.
- Always run commands inside the repository `uv` environment (`uv run ...`).
- Stay consistent with the paper and the documented G1-specific design choices. If a departure from the paper or documented defaults is needed, document it and confirm first.
- Follow the repository code style configured in [pyproject.toml](pyproject.toml).

## Validation and Commits

- Verify code changes with `uv run ruff check src tests scripts` and targeted `uv run pytest` runs covering the affected modules (for example, `uv run pytest -v tests/<test_file>.py`); reserve full `uv run pytest -v` for broad/cross-cutting changes or when explicitly requested.
- Run bounded local smoke tests to validate training changes; run full-scale training only on explicit request.
- Update [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) whenever task, simulation, reward, terrain, or model settings change.
- Remove temporary `logs/` and scratch outputs before committing.
