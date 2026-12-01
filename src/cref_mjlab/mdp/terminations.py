"""Termination conditions for CReF humanoid locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp import bad_orientation, time_out
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import out_of_terrain_bounds

from cref_mjlab.mdp.rewards import _resolve_entity_ids

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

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


__all__ = [
  "bad_orientation",
  "out_of_terrain_bounds",
  "root_height_below_feet_threshold",
  "time_out",
]
