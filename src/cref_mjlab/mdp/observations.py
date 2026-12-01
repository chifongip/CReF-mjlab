"""Observation terms for CReF actor (proprio, depth) and asymmetric critic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from cref_mjlab.mdp.rewards import _resolve_entity_ids
from cref_mjlab.robots.g1 import LOWER_BODY_JOINT_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_LOWER_BODY_CFG = SceneEntityCfg("robot", joint_names=LOWER_BODY_JOINT_NAMES)


def lower_body_joint_pos_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _LOWER_BODY_CFG,
) -> torch.Tensor:
  """Return q_t - q_0 for the 15 controlled lower-body joints."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", LOWER_BODY_JOINT_NAMES)
  default_pos = asset.data.default_joint_pos
  assert default_pos is not None
  return asset.data.joint_pos[:, jnt_ids] - default_pos[:, jnt_ids]


def lower_body_joint_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _LOWER_BODY_CFG,
) -> torch.Tensor:
  """Return qdot_t for the 15 controlled lower-body joints."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", LOWER_BODY_JOINT_NAMES)
  return asset.data.joint_vel[:, jnt_ids]
