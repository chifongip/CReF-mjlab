"""Command configurations for CReF locomotion."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply, wrap_to_pi

if TYPE_CHECKING:
  import viser
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class CReFVelocityCommand(UniformVelocityCommand):
  """Velocity command supporting non-negative forward and zero-lateral ranges in Viser."""

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Create Viser velocity sliders without crashing on zero-width (0.0, 0.0) axes."""
    del on_change, request_action
    from viser import Icon

    ranges = self.cfg.ranges
    axes = (
      ("lin_vel_x", ranges.lin_vel_x),
      ("lin_vel_y", ranges.lin_vel_y),
      ("ang_vel_z", ranges.ang_vel_z),
    )
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for label, (lo, hi) in axes:
        max_mag = max(abs(lo), abs(hi))
        if max_mag <= 0.0:
          slider = server.gui.add_slider(
            label,
            min=0.0,
            max=0.0,
            step=0.05,
            initial_value=0.0,
            disabled=True,
          )
          sliders.append(slider)
          continue

        non_negative = lo >= 0.0
        init_max = max(max_mag, 0.1)
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=init_max,
          step=0.1,
          min=0.1,
          max=10.0,
        )
        slider_min = lo if non_negative else -init_max
        slider_init = min(max(0.0, slider_min), init_max)
        slider = server.gui.add_slider(
          label,
          min=slider_min,
          max=init_max,
          step=0.05,
          initial_value=slider_init,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input, _nn=non_negative, _lo=lo) -> None:
          _s.min = min(_lo, _m.value) if _nn else -_m.value
          _s.max = _m.value

        sliders.append(slider)

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          if s.min <= 0.0 <= s.max:
            s.value = 0.0

    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx


@dataclass(kw_only=True)
class CReFVelocityCommandCfg(UniformVelocityCommandCfg):
  """UniformVelocityCommandCfg using CReFVelocityCommand for Viser zero-axis safety."""

  def build(self, env: ManagerBasedRlEnv) -> CReFVelocityCommand:
    return CReFVelocityCommand(self, env)


def snap_heading_to_tile_axis(heading: torch.Tensor) -> torch.Tensor:
  """Snap world headings to the nearest square-tile axis in {0, pi/2, pi, -pi/2}."""
  quarter = 0.5 * math.pi
  return wrap_to_pi(torch.round(heading / quarter) * quarter)


class CReFTerrainVelocityCommand(CReFVelocityCommand):
  """Forward velocity command with an episode-fixed, tile-axis-aligned heading target.

  CReF training tiles are concentric square rings, so a free heading target makes the
  robot cross gaps/stairs/platforms obliquely (a ``w`` gap becomes ``w / cos(theta)``,
  up to ``1.41 w`` at ring corners) and reach the first obstacle mid-turn. This term
  instead:

  - at episode reset, reads the spawn yaw from ``qpos`` (set by the reset event),
    snaps it to the nearest tile axis, and uses the exact spawn yaw as the initial
    heading target (no initial turning arc);
  - at mid-episode resamples, keeps the episode tile axis and re-samples only a
    small heading jitter in ``[-heading_jitter_rad, +heading_jitter_rad]`` together
    with the forward speed.
  """

  cfg: CReFTerrainVelocityCommandCfg

  def __init__(self, cfg: CReFTerrainVelocityCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.episode_axis = torch.zeros(self.num_envs, device=self.device)
    self._spawn_heading = torch.zeros(self.num_envs, device=self.device)
    self._use_spawn_heading = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.is_turn_in_place_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def _flat_column_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Return [len(env_ids)] boolean mask for envs assigned to the 'flat' terrain column."""
    terrain = getattr(self._env.scene, "terrain", None)
    if terrain is None or terrain.cfg.terrain_generator is None:
      return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    sub_names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
    if "flat" not in sub_names:
      return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    terrain_types = getattr(terrain, "terrain_types", None)
    if terrain_types is None:
      return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
    flat_col = sub_names.index("flat")
    return terrain_types[env_ids] == flat_col

  def _spawn_heading_from_qpos(self, env_ids: torch.Tensor) -> torch.Tensor:
    # Derived kinematics are stale right after reset events; read orientation from qpos.
    quat_w = self._env.sim.data.qpos[env_ids][:, self.robot.indexing.free_joint_q_adr[3:7]]
    forward_w = quat_apply(quat_w, self.robot.data.forward_vec_b[env_ids])
    return torch.atan2(forward_w[:, 1], forward_w[:, 0])

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    if isinstance(env_ids, torch.Tensor) and len(env_ids) > 0:
      if self.cfg.rel_turn_in_place_envs > 0.0:
        self.is_turn_in_place_env[env_ids] = (
          torch.rand(len(env_ids), device=self.device) < self.cfg.rel_turn_in_place_envs
        )
      else:
        self.is_turn_in_place_env[env_ids] = False
      if self.cfg.heading_command:
        heading = self._spawn_heading_from_qpos(env_ids)
        self._spawn_heading[env_ids] = heading
        self.episode_axis[env_ids] = snap_heading_to_tile_axis(heading)
        self._use_spawn_heading[env_ids] = True
    return super().reset(env_ids)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if len(env_ids) == 0:
      return
    flat_mask = self._flat_column_mask(env_ids)
    if self.cfg.heading_command:
      jitter = torch.empty(len(env_ids), device=self.device).uniform_(
        -self.cfg.heading_jitter_rad, self.cfg.heading_jitter_rad
      )
      # On obstacle columns, keep heading aligned to the episode tile axis so concentric
      # rings are crossed head-on. On the flat column, anchor mid-episode resamples to
      # the robot's current heading so switching from free curved walking back to straight
      # walking continues smoothly without triggering heading_deviation or cos_gate drops.
      base_heading = torch.where(
        flat_mask, self.robot.data.heading_w[env_ids], self.episode_axis[env_ids]
      )
      target = base_heading + jitter
      use_spawn = self._use_spawn_heading[env_ids]
      target = torch.where(use_spawn, self._spawn_heading[env_ids], target)
      self.heading_target[env_ids] = wrap_to_pi(target)
      self._use_spawn_heading[env_ids] = False

    # Flat-column free curved-walking resamples: sample direct yaw-rate commands in
    # ranges.ang_vel_z while keeping ranges.lin_vel_x (vx in [0.4, 1.0]), bypassing
    # closed-loop heading_command for rel_flat_curved_envs of non-standing, non-turn envs.
    lo_wz, hi_wz = self.cfg.ranges.ang_vel_z
    max_wz = max(abs(lo_wz), abs(hi_wz))
    if self.cfg.rel_flat_curved_envs > 0.0 and max_wz > 0.0:
      eligible = flat_mask & (~self.is_standing_env[env_ids]) & (~self.is_turn_in_place_env[env_ids])
      curved_mask = eligible & (
        torch.rand(len(env_ids), device=self.device) < self.cfg.rel_flat_curved_envs
      )
      curved_ids = env_ids[curved_mask]
      if len(curved_ids) > 0:
        self.is_heading_env[curved_ids] = False
        self.is_world_env[curved_ids] = False
        self.vel_command_b[curved_ids, 2] = torch.empty(
          len(curved_ids), device=self.device
        ).uniform_(lo_wz, hi_wz)

    # Episode-locked in-place turning envs: stay on the flat central spawn pad (vx = vy = 0)
    # and track a direct yaw-rate command bypassing closed-loop heading_command.
    turn_ids = env_ids[self.is_turn_in_place_env[env_ids]]
    if len(turn_ids) > 0 and max_wz >= self.cfg.turn_in_place_min_wz:
      self.is_standing_env[turn_ids] = False
      self.is_heading_env[turn_ids] = False
      self.is_world_env[turn_ids] = False
      self.vel_command_b[turn_ids, 0] = 0.0
      self.vel_command_b[turn_ids, 1] = 0.0
      mag = torch.empty(len(turn_ids), device=self.device).uniform_(
        self.cfg.turn_in_place_min_wz, max_wz
      )
      sign = torch.where(
        torch.rand(len(turn_ids), device=self.device) < 0.5,
        -torch.ones_like(mag),
        torch.ones_like(mag),
      )
      self.vel_command_b[turn_ids, 2] = sign * mag


@dataclass(kw_only=True)
class CReFTerrainVelocityCommandCfg(CReFVelocityCommandCfg):
  """Config for ``CReFTerrainVelocityCommand`` (tile-axis-aligned heading + in-place turns)."""

  heading_jitter_rad: float = math.radians(15.0)
  """Max heading offset from the episode tile axis at mid-episode resamples."""
  rel_turn_in_place_envs: float = 0.10
  """Fraction of episodes assigned to in-place yaw turning (vx = 0, |wz| >= min_wz)."""
  turn_in_place_min_wz: float = 0.3
  """Minimum yaw-rate magnitude (rad/s) for in-place turning episodes."""
  rel_flat_curved_envs: float = 0.50
  """Fraction of moving resamples on the 'flat' column using direct yaw-rate curved walking."""

  def build(self, env: ManagerBasedRlEnv) -> CReFTerrainVelocityCommand:
    return CReFTerrainVelocityCommand(self, env)


def make_cref_terrain_command_cfg() -> CReFTerrainVelocityCommandCfg:
  """Create the obstacle-terrain command: v_x in [0.4, 1.0] m/s with tile-axis heading.

  The 0.4 m/s speed floor on moving envs removes low-speed commands where short steps
  track perfectly and stalling at an obstacle costs almost no tracking reward; 10% of
  episodes practice in-place yaw turning on the central flat pad and 10% of remaining
  resamples are zero-velocity standing envs.
  """
  return CReFTerrainVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(4.0, 8.0),
    rel_standing_envs=0.1,
    rel_heading_envs=1.0,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=1.0,
    heading_jitter_rad=math.radians(15.0),
    rel_turn_in_place_envs=0.10,
    turn_in_place_min_wz=0.3,
    rel_flat_curved_envs=0.50,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(0.4, 1.0),
      lin_vel_y=(0.0, 0.0),
      ang_vel_z=(-1.0, 1.0),
      heading=(-math.pi, math.pi),
    ),
  )


def make_cref_command_cfg() -> CReFVelocityCommandCfg:
  """Create heading-locked forward-only velocity command config (v_x >= 0, v_y = 0)."""
  return CReFVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(4.0, 8.0),
    rel_standing_envs=0.1,
    rel_heading_envs=1.0,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=0.5,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(0.0, 1.0),
      lin_vel_y=(0.0, 0.0),
      ang_vel_z=(-0.5, 0.5),
      heading=(-math.pi, math.pi),
    ),
  )
