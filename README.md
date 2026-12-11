# CReF-mjlab

Reproduction of **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** (`docs/2603.29452v1.pdf`) on the **Unitree G1** using local **MJLab** (`../mjlab`, MuJoCo-Warp, `rsl-rl-lib==5.5.2`) and `uv`.

<p align="center">
  <img src="docs/sim2sim_auto_course.gif" width="640" alt="MuJoCo sim2sim traversal across stairs, gaps, and raised platforms">
  <br />
  <em>MuJoCo sim2sim straight-line traversal demo across stairs, gaps, and raised platforms.</em>
</p>

## Documentation

- [docs/RL_TASK_SETUP.md](docs/RL_TASK_SETUP.md): Paper-to-code specification (architecture, observations, actions, rewards, foothold placement, terrains, DR, PPO, and sim2sim).
- [docs/G1_GAIT_HYPERPARAMETERS.md](docs/G1_GAIT_HYPERPARAMETERS.md): Unitree G1 reward/command adaptations, stability bounds, empirical tuning log, and validation criteria.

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
- `CReF-G1-Flat` (Flat-plane-only gait diagnostic task with full CReF model and G1-calibrated rewards)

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

Single-GPU training (`4096` envs):

```bash
uv run train CReF-G1-Full \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 20000 \
  --agent.logger wandb
```

Multi-GPU training via `mjlab`'s `torchrunx` launcher (`--env.scene.num-envs` is **per GPU**, so 2 GPUs × `2048` matches the paper's `4096` total environments while 2 GPUs × `4096` scales to `8192` total environments):

```bash
# Use all visible GPUs (matched 4096 total envs across 2 GPUs):
uv run train CReF-G1-Full \
  --gpu-ids all \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 20000 \
  --agent.logger wandb

# Select specific physical GPUs on mixed-GPU hosts (use PCI_BUS_ID to match nvidia-smi indices):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 uv run train CReF-G1-Full \
  --gpu-ids all \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 20000 \
  --agent.logger wandb

# Resume a multi-GPU run (pass --agent.load-run so workers don't pick the newly created torchrunx dir):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,2 uv run train CReF-G1-Full \
  --gpu-ids all \
  --env.scene.num-envs 2048 \
  --agent.resume True \
  --agent.load-run 2026-12-07_13-43-32_full \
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

## MuJoCo Sim2Sim

Export any trained `.pt` checkpoint (full or actor-only playback checkpoint) to a deterministic ONNX model:

```bash
uv run python scripts/export_onnx.py \
  --task CReF-G1-Full \
  --checkpoint /path/to/model_20000.pt \
  --output /path/to/model_20000.onnx
```

Sync the standalone Python 3.10 sim2sim environment (required for `unitree-sdk2py` / Cyclone DDS on Linux x86-64; leaves the root Python 3.13 MJLab environment untouched):

```bash
./sim2sim-env.sh setup
```

Run the MuJoCo simulator and standalone CReF policy in two terminals (Xbox controller on by default, or pass `--no-joystick` + `--input keyboard` for terminal control):

```bash
# Terminal 1: MuJoCo simulator (spawns on flat ground facing stairs up -> gaps -> stairs down -> platforms)
./sim2sim-env.sh sim
# Or disable gamepad, override spawn, or hide the 3D cam_front_depth / depth-overlay visualizations:
./sim2sim-env.sh sim --no-joystick --spawn 0 0 0.8
./sim2sim-env.sh sim --no-camera-viz --no-depth-overlay

# Terminal 2: Standalone 50 Hz CReF recurrent ONNX policy
./sim2sim-env.sh policy --model-path /path/to/model_20000.onnx
# Or with keyboard control:
./sim2sim-env.sh policy --model-path /path/to/model_20000.onnx --input keyboard
```

| Action | Xbox controller | Policy terminal (`--input keyboard`) |
| :--- | :--- | :--- |
| Initialize stand pose & reset RNN | `A` + `X` | `i` |
| Start policy | `Start` | `]` |
| Toggle stand / walk | `R2` | `=` |
| Drive | Left stick (forward), right stick (yaw) | `w`/`s` (forward), `q`/`e` (yaw) |
| Zero velocity | `L2` | `z` |
| Stop policy (hold pose) | `B` + `Y` | `o` |
| Fixed forward speed / KP tuning | `A+up/down`, `L1+R1`, `Y/A+left/right`, `A+Y` | — |

In the MuJoCo window, `7`/`8` raise/lower the elastic band, `9` toggles/releases it, `3`–`6` move its anchor, and `R` toggles follow-camera recording to `logs/sim2sim/simulation.mp4`.

Validate headlessly without a display or gamepad:

```bash
./sim2sim-env.sh run python -m pytest -v tests/sim2sim
./sim2sim-env.sh run python scripts/check_sim2sim.py /path/to/model_20000.onnx \
  --output logs/sim2sim/headless.json
./sim2sim-env.sh run python scripts/sim2sim_auto_course.py /path/to/model_20000.pt \
  --record --video logs/sim2sim/auto_course.mp4
```
