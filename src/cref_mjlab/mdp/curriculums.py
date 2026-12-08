"""Curriculum terms for CReF terrain traversal."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, terrain_levels_vel

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT = SceneEntityCfg("robot")


def cref_terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
  promotion_fraction: float = 0.8,
  demotion_fraction: float = 0.5,
  max_promotion_distance: float = 4.2,
  max_demotion_distance: float = 2.0,
  min_commanded_distance: float = 1.0,
) -> dict[str, torch.Tensor]:
  """Promote or demote terrain difficulty with fall-free gating and tile-aware distance caps.

  Requires non-fall termination (time_out or out_of_terrain_bounds) for promotion so
  gravity-assisted tumbling down stairs cannot inflate curriculum levels. Uses a 4.2 m
  promotion cap (2.6 m past the 1.6 m flat run-up on 8 m concentric tiles) so robots
  must traverse the raised platform step-down, cross into the second gap, and climb/descend
  most of the staircase before advancing.
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, UniformVelocityCommand)

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - command_term.episode_start_pos_w[env_ids],
    dim=1,
  )

  time_left = env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt
  commanded_distance = torch.norm(
    command_term.commanded_displacement_w[env_ids], dim=1
  ) + torch.norm(command_term.command[env_ids, :2], dim=1) * time_left.clamp(min=0.0)

  fallen = env.termination_manager.terminated[env_ids]
  promote_thresh = torch.clamp(
    commanded_distance * promotion_fraction, max=max_promotion_distance
  )
  move_up = (
    (distance > promote_thresh) & (commanded_distance >= min_commanded_distance) & ~fallen
  )

  demote_thresh = torch.clamp(
    commanded_distance * demotion_fraction, max=max_demotion_distance
  )
  move_down = (distance < demote_thresh) & ~move_up

  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)

  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  max_level_idx = terrain_origins.shape[0] - 1
  levels = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
    "max_level_frac": torch.mean((terrain.terrain_levels >= max_level_idx).float()),
  }

  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  num_cols = terrain_origins.shape[1]
  if num_cols == len(sub_terrain_names):
    types = terrain.terrain_types
    for i, name in enumerate(sub_terrain_names):
      mask = types == i
      if mask.any():
        result[name] = torch.mean(levels[mask])

  return result


__all__ = ["cref_terrain_levels_vel", "terrain_levels_vel"]
