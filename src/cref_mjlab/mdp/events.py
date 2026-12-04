"""Reset events for CReF obstacle-terrain training."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT = SceneEntityCfg("robot")


def reset_root_state_tile_axis(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  back_offset_m: float = 0.6,
  lateral_range_m: tuple[float, float] = (-0.25, 0.25),
  yaw_jitter_rad: float = math.radians(15.0),
  z_range_m: tuple[float, float] = (0.0, 0.02),
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> None:
  """Spawn facing a square-tile axis with a run-up behind the central spawn pad.

  Samples a tile axis ``k * pi/2`` (``k`` uniform in ``{0, 1, 2, 3}``) plus a yaw jitter
  in ``[-yaw_jitter_rad, +yaw_jitter_rad]``, and places the robot ``back_offset_m``
  behind the terrain origin along that heading with a lateral offset in
  ``lateral_range_m``. On CReF's ``2 m`` central pad this gives a ``1.4-1.6 m`` run-up
  to the first obstacle (instead of as little as ``0.4 m``) and lets
  ``CReFTerrainVelocityCommand`` lock the heading target to the spawn yaw so the robot
  crosses obstacles head-on without an initial turning arc. Velocities are zeroed.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)
  if n == 0:
    return
  asset: Entity = env.scene[asset_cfg.name]
  device = env.device

  axis = torch.randint(0, 4, (n,), device=device).float() * (0.5 * math.pi)
  yaw = axis + torch.empty(n, device=device).uniform_(-yaw_jitter_rad, yaw_jitter_rad)
  lateral = torch.empty(n, device=device).uniform_(*lateral_range_m)
  dz = torch.empty(n, device=device).uniform_(*z_range_m)

  cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
  # Behind the origin along the heading, plus a lateral (heading-left) offset.
  dx = -back_offset_m * cos_y - lateral * sin_y
  dy = -back_offset_m * sin_y + lateral * cos_y

  default_root_state = asset.data.default_root_state
  assert default_root_state is not None
  root_states = default_root_state[env_ids].clone()
  positions = root_states[:, 0:3] + env.scene.env_origins[env_ids]
  positions[:, 0] += dx
  positions[:, 1] += dy
  positions[:, 2] += dz

  zeros = torch.zeros_like(yaw)
  orientations = quat_mul(root_states[:, 3:7], quat_from_euler_xyz(zeros, zeros, yaw))
  asset.write_root_link_pose_to_sim(
    torch.cat([positions, orientations], dim=-1), env_ids=env_ids
  )
  asset.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=device), env_ids=env_ids
  )


__all__ = ["reset_root_state_tile_axis"]
