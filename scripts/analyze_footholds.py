"""Analyze stair foothold touchdown distribution, MAD, and collisions (Fig. 4)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch
from mjlab.sensor import ContactSensor

from cref_mjlab.mdp.rewards import foot_vertical_contact_mask
from cref_mjlab.rl.eval_utils import make_eval_env_and_actor
from cref_mjlab.terrains.config import EVAL_TERRAIN_SPECS, make_cref_eval_terrain_cfg
from cref_mjlab.terrains.stairs import CReFStairsTerrainCfg


@torch.inference_mode()
def collect_stair_touchdowns(
  task_id: str,
  checkpoint: str,
  level: str,
  num_envs: int,
  duration_s: float,
  vx_cmd: float,
  device: str,
) -> tuple[np.ndarray, np.ndarray, float]:
  terrain_cfg = make_cref_eval_terrain_cfg("stairs", level, num_rows=1, num_cols=1)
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

  spec = EVAL_TERRAIN_SPECS["stairs"][level]
  stair_cfg = CReFStairsTerrainCfg(
    riser_height_range=(spec["riser"], spec["riser"]),
    tread_depth=spec["tread"],
    num_steps=8,
  )
  _, steps = stair_cfg.compute_steps(0.0)
  sub_origin_x = env.scene.env_origins[:, 0] - stair_cfg.spawn_x

  robot = env.scene["robot"]
  site_ids, _ = robot.find_sites(("left_foot_center", "right_foot_center"), preserve_order=True)
  contact_sensor: ContactSensor = env.scene["feet_ground_contact"]

  prev_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
  asc_pos: list[float] = []
  desc_pos: list[float] = []
  riser_collisions = 0
  total_asc_td = 0

  num_steps = int(round(duration_s / env.step_dt))
  for _ in range(num_steps):
    actions = actor(obs, stochastic_output=False)
    obs, _, dones, _ = vec_env.step(actions)
    done_mask = dones > 0
    if torch.any(done_mask):
      actor.reset(dones=dones)

    force = contact_sensor.data.force
    assert force is not None
    in_contact = foot_vertical_contact_mask(force, 5.0) & ~done_mask.unsqueeze(-1)
    touchdown = ~prev_contact & in_contact
    prev_contact.copy_(in_contact)

    if torch.any(touchdown):
      td_env, td_foot = torch.where(touchdown)
      foot_w = robot.data.site_pos_w[td_env, torch.tensor(site_ids, device=device)[td_foot]]
      local_x = (foot_w[:, 0] - sub_origin_x[td_env]).cpu().numpy()
      f_xy = torch.norm(force[td_env, td_foot, :2], dim=-1)
      f_z = torch.abs(force[td_env, td_foot, 2])
      stumbled = (f_xy > 5.0 * f_z).cpu().numpy()

      for lx, stumb in zip(local_x, stumbled, strict=True):
        for step in steps:
          if step.x_start <= lx <= step.x_end:
            rel = float(lx - step.x_start)
            if step.direction == "ascending":
              asc_pos.append(rel)
              total_asc_td += 1
              if stumb:
                riser_collisions += 1
            elif step.direction == "descending":
              desc_pos.append(rel)
            break

  vec_env.close()
  collision_pct = 100.0 * riser_collisions / max(total_asc_td, 1)
  return np.array(asc_pos), np.array(desc_pos), collision_pct


def _summary(arr: np.ndarray) -> tuple[float, float]:
  if arr.size == 0:
    return float("nan"), float("nan")
  med = float(np.median(arr))
  mad = float(np.median(np.abs(arr - med)))
  return float(np.mean(arr)), mad


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", default="CReF-G1-Full")
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--baseline-task", default="CReF-G1-FCQR")
  parser.add_argument("--baseline-checkpoint", default=None)
  parser.add_argument("--level", default="hard")
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--duration-s", type=float, default=30.0)
  parser.add_argument("--vx", type=float, default=0.6)
  parser.add_argument("--out", default="foothold_distribution.png")
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = parser.parse_args()

  asc, desc, coll = collect_stair_touchdowns(
    args.task, args.checkpoint, args.level, args.num_envs, args.duration_s, args.vx, args.device
  )
  asc_mu, asc_mad = _summary(asc)
  desc_mu, desc_mad = _summary(desc)
  print(f"Proposed Ascent:   mu={asc_mu*100:.1f} cm, MAD={asc_mad*100:.1f} cm, collision={coll:.1f}%")
  print(f"Proposed Descent:  mu={desc_mu*100:.1f} cm, MAD={desc_mad*100:.1f} cm")

  fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
  for ax, data, title in (
    (axes[0], asc, "Foot Placement Distribution - Ascending"),
    (axes[1], desc, "Foot Placement Distribution - Descending"),
  ):
    if data.size > 0:
      ax.hist(data, bins=30, range=(0.0, 0.30), density=True, alpha=0.55, label="Proposed")
    ax.set_title(title)
    ax.set_ylabel("Density")

  if args.baseline_checkpoint:
    b_asc, b_desc, b_coll = collect_stair_touchdowns(
      args.baseline_task,
      args.baseline_checkpoint,
      args.level,
      args.num_envs,
      args.duration_s,
      args.vx,
      args.device,
    )
    b_asc_mu, b_asc_mad = _summary(b_asc)
    b_desc_mu, b_desc_mad = _summary(b_desc)
    print(f"FCQR Ascent:       mu={b_asc_mu*100:.1f} cm, MAD={b_asc_mad*100:.1f} cm, collision={b_coll:.1f}%")
    print(f"FCQR Descent:      mu={b_desc_mu*100:.1f} cm, MAD={b_desc_mad*100:.1f} cm")
    if b_asc.size > 0:
      axes[0].hist(b_asc, bins=30, range=(0.0, 0.30), density=True, alpha=0.45, label="FCQR")
    if b_desc.size > 0:
      axes[1].hist(b_desc, bins=30, range=(0.0, 0.30), density=True, alpha=0.45, label="FCQR")

  for ax in axes:
    ax.legend()
  axes[1].set_xlabel("Position within stair tread (m)")
  fig.tight_layout()
  out_path = Path(args.out)
  fig.savefig(out_path, dpi=150)
  print(f"Saved plot to {out_path}")


if __name__ == "__main__":
  main()
