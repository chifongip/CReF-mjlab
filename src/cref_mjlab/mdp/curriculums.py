"""Curriculum terms for CReF terrain traversal."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, terrain_levels_vel

from cref_mjlab.mdp.kinematics_cache import get_root_pos_w

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT = SceneEntityCfg("robot")
_TERRAIN_TYPE_STATS_CACHE: WeakKeyDictionary[
  Any, tuple[int, int, torch.Tensor, list[int]]
] = WeakKeyDictionary()


def _get_terrain_type_stats(
  terrain: Any, types: torch.Tensor, num_cols: int
) -> tuple[torch.Tensor, list[int]]:
  """Cache per-column env counts and active column indices to avoid per-reset syncs."""
  ptr = types.data_ptr()
  try:
    cached = _TERRAIN_TYPE_STATS_CACHE.get(terrain)
  except TypeError:
    cached = None
  if cached is not None and cached[0] == ptr and cached[1] == num_cols:
    return cached[2], cached[3]
  counts = torch.bincount(types, minlength=num_cols)
  denom = counts.clamp(min=1).to(dtype=torch.float32)
  active_cols = [i for i, c in enumerate(counts.tolist()) if c > 0]
  try:
    _TERRAIN_TYPE_STATS_CACHE[terrain] = (ptr, num_cols, denom, active_cols)
  except TypeError:
    pass
  return denom, active_cols


def cref_terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
  promotion_fraction: float = 0.8,
  demotion_fraction: float = 0.5,
  max_promotion_distance: float = 3.0,
  max_demotion_distance: float = 2.0,
  min_commanded_distance: float = 1.0,
) -> dict[str, torch.Tensor]:
  """Promote or demote terrain difficulty with tile-aware distance caps.

  Matches RPL-mjlab's reachable promotion threshold (~2.5-3.0 m on 8 m tiles) and
  caps the demotion threshold so robots crossing an obstacle tile over a 20 s
  episode are never demoted for having walked less than ``0.5 * commanded_distance``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command_term = env.command_manager.get_term(command_name)
  assert isinstance(command_term, UniformVelocityCommand)

  distance = torch.norm(
    get_root_pos_w(env, asset)[env_ids, :2] - command_term.episode_start_pos_w[env_ids],
    dim=1,
  )

  time_left = env.max_episode_length_s - env.episode_length_buf[env_ids] * env.step_dt
  commanded_distance = torch.norm(
    command_term.commanded_displacement_w[env_ids], dim=1
  ) + torch.norm(command_term.command[env_ids, :2], dim=1) * time_left.clamp(min=0.0)

  promote_thresh = torch.clamp(
    commanded_distance * promotion_fraction, max=max_promotion_distance
  )
  move_up = (distance > promote_thresh) & (commanded_distance >= min_commanded_distance)

  demote_thresh = torch.clamp(
    commanded_distance * demotion_fraction, max=max_demotion_distance
  )
  move_down = (distance < demote_thresh) & ~move_up

  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
  }

  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  num_cols = terrain_origins.shape[1]
  if num_cols == len(sub_terrain_names):
    types = terrain.terrain_types
    denom, active_cols = _get_terrain_type_stats(terrain, types, num_cols)
    sums = torch.zeros(num_cols, dtype=levels.dtype, device=levels.device)
    sums.scatter_add_(0, types, levels)
    means = sums / denom
    for i in active_cols:
      result[sub_terrain_names[i]] = means[i]

  return result


__all__ = ["cref_terrain_levels_vel", "terrain_levels_vel"]
