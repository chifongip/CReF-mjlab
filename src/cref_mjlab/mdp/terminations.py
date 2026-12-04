"""Termination conditions for CReF humanoid locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp import time_out
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import out_of_terrain_bounds

from cref_mjlab.mdp.kinematics_cache import (
  get_body_pos_w,
  get_projected_gravity_b,
  get_root_pos_w,
)
from cref_mjlab.mdp.rewards import _resolve_entity_ids

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT = SceneEntityCfg("robot")


def bad_orientation(
  env: ManagerBasedRlEnv,
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Terminate when root tilt angle exceeds ``limit_angle`` using cached projected gravity."""
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = get_projected_gravity_b(env, asset)
  return torch.acos(torch.clamp(-projected_gravity[:, 2], -1.0, 1.0)).abs() > limit_angle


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
  min_foot_z = get_body_pos_w(env, asset, body_ids)[..., 2].min(dim=-1).values
  return (get_root_pos_w(env, asset)[:, 2] - min_foot_z) < min_rel_height


__all__ = [
  "bad_orientation",
  "out_of_terrain_bounds",
  "root_height_below_feet_threshold",
  "time_out",
]
