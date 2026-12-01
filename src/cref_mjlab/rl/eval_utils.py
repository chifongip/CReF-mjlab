"""Shared checkpoint loading and environment helpers for CReF evaluation scripts."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

# Avoid unwritable ~/.config/matplotlib warnings on headless systems.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch

from cref_mjlab.rl.actor import CReFActorModel
from cref_mjlab.rl.runner import CReFOnPolicyRunner

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnvCfg
  from mjlab.rl import RslRlVecEnvWrapper


def make_eval_env_and_actor(
  task_id: str,
  checkpoint: str | Path,
  device: str,
  num_envs: int,
  terrain_cfg=None,
  episode_length_s: float = 40.0,
  forward_vx: float | None = None,
) -> tuple[RslRlVecEnvWrapper, CReFActorModel]:
  """Instantiate an evaluation environment and load a trained CReF policy checkpoint."""
  # Lazy imports avoid triggering mjlab task entry-point loading while cref_mjlab.rl initializes.
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

  import cref_mjlab.tasks  # noqa: F401

  env_cfg: ManagerBasedRlEnvCfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = num_envs
  env_cfg.episode_length_s = episode_length_s
  env_cfg.observations["proprio"].enable_corruption = False
  env_cfg.events.pop("push_robot", None)
  if terrain_cfg is not None:
    env_cfg.scene.terrain = terrain_cfg

  if forward_vx is not None and "twist" in env_cfg.commands:
    cmd_cfg = cast(UniformVelocityCommandCfg, env_cfg.commands["twist"])
    cmd_cfg.ranges.lin_vel_x = (forward_vx, forward_vx)
    cmd_cfg.ranges.lin_vel_y = (0.0, 0.0)
    cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.rel_forward_envs = 0.0
    cmd_cfg.resampling_time_range = (1e9, 1e9)

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(raw_env)

  rl_cfg = load_rl_cfg(task_id)
  runner_cls = load_runner_cls(task_id) or CReFOnPolicyRunner
  runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=None, device=device)
  runner.load(str(checkpoint), map_location=device)
  actor = runner.alg.actor
  assert isinstance(actor, CReFActorModel)
  actor.eval()
  actor.reset()
  return vec_env, actor


def quat_to_roll_pitch(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Convert [B, 4] (w, x, y, z) quaternions to roll and pitch angles in radians."""
  w, x, y, z = quat_wxyz.unbind(dim=-1)
  sinr_cosp = 2.0 * (w * x + y * z)
  cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
  roll = torch.atan2(sinr_cosp, cosr_cosp)

  sinp = torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
  pitch = torch.asin(sinp)
  return roll, pitch
