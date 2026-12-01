"""Analyze learned highway gate beta_t across terrain, contact, and posture (Fig. 6)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch
from mjlab.sensor import ContactSensor
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg

from cref_mjlab.mdp.rewards import foot_vertical_contact_mask
from cref_mjlab.rl.eval_utils import make_eval_env_and_actor, quat_to_roll_pitch
from cref_mjlab.terrains.gap import CReFGapTerrainCfg
from cref_mjlab.terrains.platform import CReFFlatTerrainCfg, CReFPlatformTerrainCfg
from cref_mjlab.terrains.stairs import CReFStairsTerrainCfg


def _make_mixed_analysis_terrain() -> TerrainEntityCfg:
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      seed=7,
      curriculum=True,
      size=(14.0, 4.0),
      border_width=2.0,
      num_rows=1,
      num_cols=4,
      sub_terrains={
        "flat": CReFFlatTerrainCfg(proportion=0.25),
        "stairs": CReFStairsTerrainCfg(
          proportion=0.25, riser_height_range=(0.15, 0.15), tread_depth=0.30
        ),
        "gap": CReFGapTerrainCfg(proportion=0.25, gap_width_range=(0.50, 0.50)),
        "platform": CReFPlatformTerrainCfg(
          proportion=0.25, platform_height_range=(0.30, 0.30)
        ),
      },
    ),
  )


@torch.inference_mode()
def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", default="CReF-G1-Full")
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--duration-s", type=float, default=25.0)
  parser.add_argument("--vx", type=float, default=0.6)
  parser.add_argument("--out", default="highway_gate_analysis.png")
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = parser.parse_args()

  vec_env, actor = make_eval_env_and_actor(
    task_id=args.task,
    checkpoint=args.checkpoint,
    device=args.device,
    num_envs=args.num_envs,
    terrain_cfg=_make_mixed_analysis_terrain(),
    episode_length_s=args.duration_s,
    forward_vx=args.vx,
  )
  env = vec_env.unwrapped
  obs, _ = vec_env.reset()

  terrain = env.scene.terrain
  assert terrain is not None and terrain.cfg.terrain_generator is not None
  terrain_names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
  terrain_types = terrain.terrain_types

  robot = env.scene["robot"]
  contact_sensor: ContactSensor = env.scene["feet_ground_contact"]
  num_steps = int(round(args.duration_s / env.step_dt))

  times = np.arange(num_steps) * env.step_dt
  by_terrain: dict[str, list[float]] = {n: [] for n in terrain_names}
  by_contact: dict[str, list[float]] = {
    "single_support": [],
    "double_support": [],
    "flight": [],
  }
  by_posture: dict[str, list[float]] = {"stable": [], "risky": []}

  for _ in range(num_steps):
    actions = actor(obs, stochastic_output=False)
    if actor.last_highway_gate is None:
      raise ValueError(f"Task '{args.task}' does not expose a learned highway gate.")
    gate_mean = actor.last_highway_gate.mean(dim=-1)  # [B]

    for idx, name in enumerate(terrain_names):
      m = terrain_types == idx
      by_terrain[name].append(float(gate_mean[m].mean()) if m.any() else float("nan"))

    force = contact_sensor.data.force
    assert force is not None
    n_contacts = foot_vertical_contact_mask(force, 5.0).sum(dim=-1)
    for key, mask in (
      ("single_support", n_contacts == 1),
      ("double_support", n_contacts == 2),
      ("flight", n_contacts == 0),
    ):
      by_contact[key].append(float(gate_mean[mask].mean()) if mask.any() else float("nan"))

    roll, pitch = quat_to_roll_pitch(robot.data.root_link_quat_w)
    risky = (roll.abs() > 0.20) | (pitch.abs() > 0.20)
    by_posture["risky"].append(float(gate_mean[risky].mean()) if risky.any() else float("nan"))
    by_posture["stable"].append(
      float(gate_mean[~risky].mean()) if (~risky).any() else float("nan")
    )

    obs, _, dones, _ = vec_env.step(actions)
    if torch.any(dones > 0):
      actor.reset(dones=dones)

  vec_env.close()

  fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
  for name, vals in by_terrain.items():
    axes[0].plot(times, vals, label=name)
  axes[0].set_title("Highway Gate by Terrain Type")

  for name, vals in by_contact.items():
    axes[1].plot(times, vals, label=name)
  axes[1].set_title("Highway Gate by Contact Phase")

  for name, vals in by_posture.items():
    axes[2].plot(times, vals, label=name)
  axes[2].set_title("Highway Gate by Posture State")
  axes[2].set_xlabel("Time (s)")

  for ax in axes:
    ax.set_ylabel("Mean Gate")
    ax.legend()

  fig.tight_layout()
  out_path = Path(args.out)
  fig.savefig(out_path, dpi=150)
  print(f"Saved highway gate analysis plot to {out_path}")


if __name__ == "__main__":
  main()
