"""Command configurations for CReF locomotion."""

from __future__ import annotations

import math

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg


def make_cref_command_cfg() -> UniformVelocityCommandCfg:
  """Create heading-locked velocity command config supporting standing and omni-directional gait."""
  return UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(4.0, 8.0),
    rel_standing_envs=0.1,
    rel_heading_envs=1.0,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=0.5,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.2, 1.0),
      lin_vel_y=(-0.2, 0.2),
      ang_vel_z=(-0.5, 0.5),
      heading=(-math.pi, math.pi),
    ),
  )
