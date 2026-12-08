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
  log_root: str | Path = "logs/rsl_rl",
) -> tuple[RslRlVecEnvWrapper, CReFActorModel]:
  """Instantiate an evaluation environment and load a trained CReF policy checkpoint."""
  # Lazy imports avoid triggering mjlab task entry-point loading while cref_mjlab.rl initializes.
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
  from mjlab.utils.os import get_checkpoint_path

  import cref_mjlab.tasks  # noqa: F401
  from cref_mjlab.rl.runner import CReFOnPolicyRunner

  rl_cfg = load_rl_cfg(task_id)
  if str(checkpoint) == "latest":
    log_root_path = (Path(log_root) / rl_cfg.experiment_name).resolve()
    checkpoint_path = get_checkpoint_path(
      log_root_path, rl_cfg.load_run, rl_cfg.load_checkpoint
    )
  else:
    checkpoint_path = Path(checkpoint)
  if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

  env_cfg: ManagerBasedRlEnvCfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = num_envs
  env_cfg.episode_length_s = episode_length_s
  env_cfg.observations["proprio"].enable_corruption = False
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("randomize_terrain", None)
  if terrain_cfg is not None:
    env_cfg.scene.terrain = terrain_cfg
    # Table II/III evaluation tracks run along +X from the terrain origin: spawn facing
    # +X (yaw = 0) instead of the training reset's random/tile-axis yaw.
    from mjlab.envs import mdp as envs_mdp
    from mjlab.managers.event_manager import EventTermCfg

    env_cfg.events["reset_base"] = EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (0.0, 0.0), "y": (-0.3, 0.3), "z": (0.0, 0.02), "yaw": (0.0, 0.0)},
        "velocity_range": {},
      },
    )

  if forward_vx is not None and "twist" in env_cfg.commands:
    cmd_cfg = cast(UniformVelocityCommandCfg, env_cfg.commands["twist"])
    cmd_cfg.heading_command = False
    cmd_cfg.rel_heading_envs = 0.0
    cmd_cfg.ranges.heading = None
    cmd_cfg.ranges.lin_vel_x = (forward_vx, forward_vx)
    cmd_cfg.ranges.lin_vel_y = (0.0, 0.0)
    cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.rel_forward_envs = 0.0
    if hasattr(cmd_cfg, "rel_turn_in_place_envs"):
      cmd_cfg.rel_turn_in_place_envs = 0.0  # type: ignore[attr-defined]
    cmd_cfg.resampling_time_range = (1e9, 1e9)

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(raw_env)

  runner_cls = load_runner_cls(task_id) or CReFOnPolicyRunner
  runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=None, device=device)
  runner.load(
    str(checkpoint_path),
    load_cfg={"actor": True},
    strict=True,
    map_location=device,
  )
  actor = runner.get_inference_policy(device=device)
  assert isinstance(actor, CReFActorModel)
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
