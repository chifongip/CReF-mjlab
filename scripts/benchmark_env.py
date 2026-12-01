"""Benchmark GPU VRAM usage, FPS scaling, and depth sanity across num_envs."""

from __future__ import annotations

import argparse
import time

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import cref_mjlab.tasks  # noqa: F401


def benchmark_single(task_id: str, num_envs: int, steps: int, device: str) -> dict:
  if device.startswith("cuda"):
    torch.empty(1, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

  cfg = load_env_cfg(task_id, play=False)
  cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  obs, _ = env.reset()
  action_dim = env.action_manager.total_action_dim
  actions = torch.zeros(num_envs, action_dim, device=device)

  # Warmup CUDA graphs & kernels.
  for _ in range(5):
    obs, _, _, _, _ = env.step(actions)

  if device.startswith("cuda"):
    torch.cuda.synchronize(device)
  t0 = time.perf_counter()
  for _ in range(steps):
    obs, _, _, _, _ = env.step(actions)
  if device.startswith("cuda"):
    torch.cuda.synchronize(device)
  elapsed = time.perf_counter() - t0

  depth = obs["depth"]
  peak_vram_gb = (
    torch.cuda.max_memory_allocated(device) / (1024**3)
    if device.startswith("cuda")
    else 0.0
  )
  fps = (num_envs * steps) / max(elapsed, 1e-9)
  stats = {
    "num_envs": num_envs,
    "steps": steps,
    "elapsed_s": elapsed,
    "fps": fps,
    "peak_vram_gb": peak_vram_gb,
    "depth_min": float(depth.min()),
    "depth_max": float(depth.max()),
    "depth_mean": float(depth.mean()),
    "depth_finite": bool(torch.isfinite(depth).all()),
  }
  env.close()
  return stats


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", default="CReF-G1-Full")
  parser.add_argument("--num-envs-list", type=int, nargs="+", default=[64, 256, 512])
  parser.add_argument("--steps", type=int, default=40)
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = parser.parse_args()

  print(f"Benchmarking {args.task} on {args.device} ({args.steps} steps/run):")
  print("| num_envs | FPS (env-steps/s) | Peak VRAM (GB) | Depth [min, max] | Finite |")
  print("| ---: | ---: | ---: | :---: | :---: |")
  for n in args.num_envs_list:
    s = benchmark_single(args.task, n, args.steps, args.device)
    print(
      f"| {s['num_envs']} | {s['fps']:.1f} | {s['peak_vram_gb']:.2f} | "
      f"[{s['depth_min']:.3f}, {s['depth_max']:.3f}] | {s['depth_finite']} |"
    )


if __name__ == "__main__":
  main()
