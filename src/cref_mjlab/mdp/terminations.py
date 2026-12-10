"""Termination conditions for CReF humanoid locomotion."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.envs.mdp import bad_orientation, time_out
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, out_of_terrain_bounds
from mjlab.utils.lab_api.math import wrap_to_pi

from cref_mjlab.mdp.rewards import (
  _is_terrain_type,
  _resolve_entity_ids,
  foot_vertical_contact_mask,
)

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
  is_heading = command_term.is_heading_env
  heading_err = torch.abs(wrap_to_pi(asset.data.heading_w - command_term.heading_target))
  return is_moving & is_heading & (heading_err > max_heading_error_rad)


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


class ClimbSameStepTermination(ManagerTermBase):
  """Terminate episodes that repeatedly climb stairs using same-step landings.

  Counts touchdowns where a foot climbs up (> ``stair_elev_thresh_m``) yet lands at
  the same elevation as the stance foot (``|z_td - z_stance| < stair_elev_thresh_m``)
  without overtaking by ``stair_min_overtake_m`` during forward walking. Reaching
  ``max_count`` (default 3) terminates as a failure (``time_out=False``), blocking
  curriculum promotion and cutting off same-step local optima on low stairs while
  never firing on flat ground, stairs_down, gaps, in-place turns, or single-step
  platforms (at most 1 step-up).
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.command_name: str = str(params.get("command_name", "twist"))
    self.max_count: int = int(params.get("max_count", 3))
    self.stair_min_overtake_m: float = float(params.get("stair_min_overtake_m", 0.20))
    self.stair_elev_thresh_m: float = float(params.get("stair_elev_thresh_m", 0.035))
    self.min_cmd_vx: float = float(params.get("min_cmd_vx", 0.3))
    self.min_air_time_s: float = float(params.get("min_air_time_s", 0.10))
    self.force_threshold: float = float(params.get("force_threshold", 5.0))

    self.robot: Entity = env.scene["robot"]
    site_ids, _ = self.robot.find_sites(
      ("left_foot_center", "right_foot_center"), preserve_order=True
    )
    self.foot_site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)
    self._prev_raw_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._prev_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._air_time = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_td_pos = torch.zeros(self.num_envs, 2, 3, dtype=torch.float32, device=self.device)
    self._has_ever_contacted = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._same_step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False
    self._prev_contact[env_ids] = False
    self._air_time[env_ids] = 0.0
    self._last_td_pos[env_ids] = 0.0
    self._has_ever_contacted[env_ids] = False
    self._same_step_count[env_ids] = 0

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    touchdown = ~self._prev_contact & in_contact
    self._air_time = self._air_time + env.step_dt

    foot_pos_w = self.robot.data.site_pos_w[:, self.foot_site_ids]  # [B, 2, 3]

    if torch.any(touchdown):
      td_env, td_foot = torch.where(touchdown)
      other_foot = 1 - td_foot
      other_in_contact = in_contact[td_env, other_foot]
      air_ok = self._air_time[td_env, td_foot] >= (self.min_air_time_s - 1e-6)
      ever_ok = self._has_ever_contacted[td_env, td_foot] & self._has_ever_contacted[
        td_env, other_foot
      ]

      cmd = env.command_manager.get_command(self.command_name)
      assert cmd is not None
      fwd_cmd_ok = cmd[td_env, 0] >= self.min_cmd_vx

      # Compare against current stance position when the other foot is planted (catching
      # normal double-support and simultaneous two-foot bunny-hops), or fall back to its
      # last landed foothold when airborne (blocking 20 ms pre-touchdown hop-swap evasion).
      other_ref_pos = torch.where(
        other_in_contact.unsqueeze(-1),
        foot_pos_w[td_env, other_foot],
        self._last_td_pos[td_env, other_foot],
      )
      delta_xy = foot_pos_w[td_env, td_foot, :2] - other_ref_pos[:, :2]
      qw, qx, qy, qz = self.robot.data.root_link_quat_w[td_env].unbind(dim=-1)
      fwd_xy = torch.stack(
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)], dim=-1
      )
      fwd_xy = fwd_xy / fwd_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      overtake = (delta_xy * fwd_xy).sum(dim=-1)

      td_z = foot_pos_w[td_env, td_foot, 2]
      own_prev_z = self._last_td_pos[td_env, td_foot, 2]
      other_ref_z = other_ref_pos[:, 2]
      climbed_same_elev = ((td_z - own_prev_z) > self.stair_elev_thresh_m) & (
        torch.abs(td_z - other_ref_z) < self.stair_elev_thresh_m
      )
      stairs_up_mask = _is_terrain_type(env, "stairs_up")
      if stairs_up_mask is not None:
        climbed_same_elev = climbed_same_elev & stairs_up_mask[td_env]
      is_climb_same_step = (
        air_ok
        & ever_ok
        & fwd_cmd_ok
        & climbed_same_elev
        & (overtake < self.stair_min_overtake_m)
      )
      self._same_step_count.index_add_(0, td_env, is_climb_same_step.long())
      self._last_td_pos[td_env, td_foot] = foot_pos_w[td_env, td_foot]

    first_contact = in_contact & ~self._has_ever_contacted
    if torch.any(first_contact):
      self._last_td_pos = torch.where(first_contact.unsqueeze(-1), foot_pos_w, self._last_td_pos)
    self._has_ever_contacted |= in_contact
    self._air_time = torch.where(in_contact, torch.zeros_like(self._air_time), self._air_time)
    self._prev_contact.copy_(in_contact)
    return self._same_step_count >= self.max_count


__all__ = [
  "ClimbSameStepTermination",
  "StallTermination",
  "bad_orientation",
  "heading_deviation_exceeded",
  "out_of_terrain_bounds",
  "root_height_below_feet_threshold",
  "time_out",
]
