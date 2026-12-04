"""Command configurations for CReF locomotion."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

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
