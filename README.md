# CReF-mjlab

Reproduction of **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** (`docs/2603.29452v1.pdf`) on the **Unitree G1** using local **MJLab** (`../mjlab`, MuJoCo-Warp, `rsl-rl-lib==5.5.2`) and `uv`.

See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the paper-to-code mapping and [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md) for the complete RL task configuration summary (observations, actions, rewards, terrains, curriculums, domain randomization, and terminations).

## Setup (`uv`)

```bash
cd /home/ubuntu/RPL-Migration/CReF-mjlab
uv sync --python 3.13 --extra cu130 --group dev
```

Verify registered tasks:

```bash
uv run list-envs
```

Registered tasks:
- `CReF-G1-Full` (Cross-modal attention + GRF + GRU/Highway gate + Foothold placement reward)
- `CReF-G1-NoCrossAttn` (Ablation: mean-pooled depth tokens)
- `CReF-G1-NoGRF` (Ablation: matched-depth/width residual MLP)
- `CReF-G1-NoHighwayGate` (Ablation: decode directly from GRU feature)
- `CReF-G1-FCQR` (Foothold reward replaced with BeamDojo-style FCQR baseline)
- `CReF-G1-Flat` (Flat-plane-only diagnostic task with full CReF model and Table I rewards)

## Local Smoke Tests & Benchmarks

Run the unit & integration test suite:

```bash
uv run pytest -v
```

Benchmark GPU VRAM and simulation + depth-rendering FPS:

```bash
uv run python scripts/benchmark_env.py --num-envs-list 64 256 512 --steps 40
```

Run a quick 3-iteration local training smoke test:

```bash
uv run train CReF-G1-Full \
  --env.scene.num-envs 32 \
  --agent.max-iterations 3 \
  --agent.num-steps-per-env 16 \
  --agent.logger tensorboard \
  --log-root /tmp/cref_smoke
```

## Full-Scale Training (GPU Server)

Single-GPU (`4096` envs, ~5 GB VRAM):

```bash
uv run train CReF-G1-Full \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 20000 \
  --agent.logger wandb
```

Multi-GPU DDP (`--gpu-ids all`, keeping total environments at `4096` by setting `--env.scene.num-envs $((4096 / N_GPUS))`, e.g., `1024` per GPU on 4 GPUs):

```bash
uv run train CReF-G1-Full \
  --gpu-ids all \
  --env.scene.num-envs 1024 \
  --agent.max-iterations 20000 \
  --agent.logger wandb
```

## Playback (`uv run play`)

Play back any trained or actor-only playback checkpoint using `mjlab`'s interactive viewer (`viser` or `native`) with live checkpoint hot-swapping and optional offscreen video recording:

```bash
# Latest local checkpoint for a specific task variant (isolated per task via load_run):
uv run play CReF-G1-Full --checkpoint-file latest

# Explicit local checkpoint (full training checkpoint or actor-only playback checkpoint):
uv run play CReF-G1-Full --checkpoint-file /path/to/model_20000.pt

# From a W&B run:
uv run play CReF-G1-Full --wandb-run-path entity/project/run_id

# Record an MP4 clip (saved under <checkpoint_dir>/videos/play/) or visualize multiple envs:
uv run play CReF-G1-Full --checkpoint-file latest --video True --video-length 200
uv run play CReF-G1-Full --checkpoint-file latest --num-envs 16 --viewer viser
```

## Evaluation & Paper Analysis Scripts

- **Table II & Table III (Terrain Traversal SR & Stair Ascent/Descent Failures)**:
  ```bash
  uv run python scripts/eval_traversal.py --task CReF-G1-Full --checkpoint /path/to/model_20000.pt
  ```
- **Fig. 4 (Stair Foothold Distribution, MAD, Collision Rate)**:
  ```bash
  uv run python scripts/analyze_footholds.py --task CReF-G1-Full --checkpoint /path/to/model_20000.pt
  ```
- **Fig. 6 (Highway Gate Behavior Analysis)**:
  ```bash
  uv run python scripts/analyze_highway_gate.py --task CReF-G1-Full --checkpoint /path/to/model_20000.pt
  ```
