"""Evaluate trained CReF policy on Table II (traversal SR) and Table III (stair failures)."""

from __future__ import annotations

import argparse

import mjlab  # noqa: F401
import torch

from cref_mjlab.rl.eval_utils import make_eval_env_and_actor
from cref_mjlab.terrains.config import EVAL_TERRAIN_SPECS, make_cref_eval_terrain_cfg
from cref_mjlab.terrains.stairs import CReFStairsTerrainCfg


@torch.inference_mode()
def evaluate_cell(
  task_id: str,
  checkpoint: str,
  category: str,
  level: str,
  num_envs: int,
  duration_s: float,
  vx_cmd: float,
  device: str,
) -> dict:
  terrain_cfg = make_cref_eval_terrain_cfg(category, level, num_rows=1, num_cols=1)
  vec_env, actor = make_eval_env_and_actor(
    task_id=task_id,
    checkpoint=checkpoint,
    device=device,
    num_envs=num_envs,
    terrain_cfg=terrain_cfg,
    episode_length_s=duration_s,
    forward_vx=vx_cmd,
  )
  env = vec_env.unwrapped
  obs, _ = vec_env.reset()

  robot = env.scene["robot"]
  start_x = env.scene.env_origins[:, 0].clone()
  max_dx = torch.zeros(num_envs, device=device)
  ever_fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
  ever_reached = torch.zeros(num_envs, dtype=torch.bool, device=device)
  fail_dx = torch.full((num_envs,), float("inf"), device=device)

  # Target traversal distance past the obstacle track.
  if category == "stairs":
    sub = CReFStairsTerrainCfg(
      riser_height_range=(EVAL_TERRAIN_SPECS["stairs"][level]["riser"],) * 2,
      tread_depth=EVAL_TERRAIN_SPECS["stairs"][level]["tread"],
      num_steps=8,
    )
    _, steps = sub.compute_steps(0.0)
    ascent_end_dx = steps[7].x_end - sub.spawn_x
    descent_end_dx = steps[-1].x_end - sub.spawn_x
    target_dx = descent_end_dx
  elif category == "gap":
    target_dx = 6.8
    ascent_end_dx = descent_end_dx = 0.0
  else:
    target_dx = 7.5
    ascent_end_dx = descent_end_dx = 0.0

  num_steps = int(round(duration_s / env.step_dt))
  for _ in range(num_steps):
    # Capture pre-step displacement before auto-reset overwrites done env poses.
    dx_pre = robot.data.root_link_pos_w[:, 0] - start_x
    alive = ~ever_fallen
    max_dx = torch.where(alive, torch.maximum(max_dx, dx_pre), max_dx)
    ever_reached |= alive & (dx_pre >= target_dx)

    actions = actor(obs, stochastic_output=False)
    obs, _, dones, extras = vec_env.step(actions)

    time_outs = extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool))
    fell_now = alive & (dones > 0) & ~time_outs
    fail_dx = torch.where(fell_now, max_dx, fail_dx)
    ever_fallen |= fell_now
    if torch.any(dones > 0):
      actor.reset(dones=dones)

  success = (~ever_fallen) & (ever_reached | (max_dx >= target_dx))
  result = {
    "sr": 100.0 * float(success.float().mean()),
    "num_envs": num_envs,
    "num_success": int(success.sum()),
  }
  if category == "stairs":
    progress_dx = torch.where(ever_fallen, fail_dx, max_dx)
    fail_up = int(((~success) & (progress_dx < ascent_end_dx)).sum())
    fail_down = int(((~success) & (progress_dx >= ascent_end_dx)).sum())
    result["fail_up"] = fail_up
    result["fail_down"] = fail_down

  vec_env.close()
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", default="CReF-G1-Full")
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--num-envs", type=int, default=2000)
  parser.add_argument("--duration-s", type=float, default=40.0)
  parser.add_argument("--vx", type=float, default=0.6)
  parser.add_argument("--categories", nargs="+", default=["stairs", "gap", "platform"])
  parser.add_argument("--levels", nargs="+", default=["easy", "medium", "hard", "ood"])
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = parser.parse_args()

  levels = tuple(args.levels)
  categories = tuple(args.categories)

  sr_table: dict[str, dict[str, dict]] = {}
  all_srs = []
  for cat in categories:
    sr_table[cat] = {}
    for lvl in levels:
      res = evaluate_cell(
        args.task, args.checkpoint, cat, lvl, args.num_envs, args.duration_s, args.vx, args.device
      )
      sr_table[cat][lvl] = res
      all_srs.append(res["sr"])

  overall = sum(all_srs) / max(len(all_srs), 1)
  header = " | ".join(lvl.capitalize() for lvl in levels)
  sep = " | ".join("---:" for _ in levels)
  print("\n### Table II: Terrain Traversal Success Rates (%)")
  print(f"| Category | {header} |")
  print(f"| :--- | {sep} |")
  for cat in categories:
    row = " | ".join(f"{sr_table[cat][lvl]['sr']:.2f}" for lvl in levels)
    print(f"| {cat} | {row} |")
  print(f"\nOverall ({len(all_srs)} cells): {overall:.2f}%")

  if "stairs" in sr_table:
    print("\n### Table III: Stair Failures (Ascent / Descent)")
    print("| Level | Up Failures | Down Failures |")
    print("| :--- | ---: | ---: |")
    for lvl in levels:
      r = sr_table["stairs"][lvl]
      print(f"| {lvl} | {r['fail_up']} | {r['fail_down']} |")


if __name__ == "__main__":
  main()
