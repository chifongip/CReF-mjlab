"""Observation terms for CReF actor (proprio, depth) and asymmetric critic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from cref_mjlab.mdp.kinematics_cache import (
  get_projected_gravity_b,
  get_root_ang_vel_b,
  get_root_lin_vel_b,
)
from cref_mjlab.mdp.rewards import _resolve_entity_ids
from cref_mjlab.robots.g1 import LOWER_BODY_JOINT_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ROBOT = SceneEntityCfg("robot")
_LOWER_BODY_CFG = SceneEntityCfg("robot", joint_names=LOWER_BODY_JOINT_NAMES)


def cached_base_lin_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Per-step cached root linear velocity in body frame (shared across obs & rewards)."""
  asset: Entity = env.scene[asset_cfg.name]
  return get_root_lin_vel_b(env, asset)


def cached_base_ang_vel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Per-step cached root angular velocity in body frame (shared across obs & rewards)."""
  asset: Entity = env.scene[asset_cfg.name]
  return get_root_ang_vel_b(env, asset)


def cached_projected_gravity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Per-step cached projected gravity vector in body frame (shared across obs & rewards)."""
  asset: Entity = env.scene[asset_cfg.name]
  return get_projected_gravity_b(env, asset)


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
