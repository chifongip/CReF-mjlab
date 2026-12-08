"""Termination conditions for CReF humanoid locomotion."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp import bad_orientation, time_out
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, out_of_terrain_bounds
from mjlab.utils.lab_api.math import wrap_to_pi

from cref_mjlab.mdp.rewards import _resolve_entity_ids

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.termination_manager import TerminationTermCfg

_DEFAULT_ROBOT = SceneEntityCfg("robot")


def root_height_below_feet_threshold(
  env: ManagerBasedRlEnv,
  min_rel_height: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Terminate when pelvis drops too close to (or below) the lower foot."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = _resolve_entity_ids(
    asset, asset_cfg, "body", ("left_ankle_roll_link", "right_ankle_roll_link")
  )
  min_foot_z = asset.data.body_link_pos_w[:, body_ids, 2].min(dim=-1).values
  return (asset.data.root_link_pos_w[:, 2] - min_foot_z) < min_rel_height


def heading_deviation_exceeded(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  max_heading_error_rad: float = math.radians(75.0),
  min_cmd_speed: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Terminate when moving robot turns sharply away from the episode heading target.

  Prevents obstacle-avoidance exploits (e.g., turning 90-180 deg away from stairs to
  collect survival rewards along the flat spawn pad). Only active on heading-controlled
  moving commands.
  """
  command_term = env.command_manager.get_term(command_name)
  if not isinstance(command_term, UniformVelocityCommand) or not command_term.cfg.heading_command:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  asset: Entity = env.scene[asset_cfg.name]
  cmd = command_term.command
  is_moving = torch.norm(cmd[:, :2], dim=-1) >= min_cmd_speed
  heading_err = torch.abs(wrap_to_pi(asset.data.heading_w - command_term.heading_target))
  return is_moving & (heading_err > max_heading_error_rad)


class StallTermination(ManagerTermBase):
  """Terminate moving robots that march in place without making net horizontal progress.

  Tracks a rolling ``window_s`` ring buffer of root XY positions. When an environment
  has been continuously commanded to move (``||cmd_xy|| >= min_cmd_speed``) for the
  entire window and its net horizontal displacement over that window is below
  ``min_displacement_m``, terminates as a failure so stalling in front of hard obstacles
  cannot farm unconditional survival rewards.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.command_name: str = str(params.get("command_name", "twist"))
    self.min_cmd_speed: float = float(params.get("min_cmd_speed", 0.3))
    self.window_s: float = float(params.get("window_s", 3.5))
    self.min_displacement_m: float = float(params.get("min_displacement_m", 0.35))
    self.window_steps: int = max(1, round(self.window_s / env.step_dt))
    self.asset_cfg: SceneEntityCfg = params.get("asset_cfg", _DEFAULT_ROBOT)

    self._pos_history = torch.zeros(
      self.num_envs, self.window_steps, 2, dtype=torch.float32, device=self.device
    )
    self._moving_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self._cursor: int = 0

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._pos_history[env_ids] = 0.0
    self._moving_steps[env_ids] = 0

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    asset: Entity = env.scene[self.asset_cfg.name]
    pos_xy = asset.data.root_link_pos_w[:, :2]
    cmd = env.command_manager.get_command(self.command_name)
    assert cmd is not None
    is_moving = torch.norm(cmd[:, :2], dim=-1) >= self.min_cmd_speed

    oldest_xy = self._pos_history[:, self._cursor]
    ready = self._moving_steps >= self.window_steps
    disp = torch.norm(pos_xy - oldest_xy, dim=-1)
    stalled = is_moving & ready & (disp < self.min_displacement_m)

    self._pos_history[:, self._cursor] = pos_xy
    self._cursor = (self._cursor + 1) % self.window_steps
    self._moving_steps = torch.where(
      is_moving, self._moving_steps + 1, torch.zeros_like(self._moving_steps)
    )
    return stalled


__all__ = [
  "StallTermination",
  "bad_orientation",
  "heading_deviation_exceeded",
  "out_of_terrain_bounds",
  "root_height_below_feet_threshold",
  "time_out",
]
