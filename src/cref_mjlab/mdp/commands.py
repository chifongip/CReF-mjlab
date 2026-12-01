"""Command configurations for CReF locomotion."""

from __future__ import annotations

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg


def make_cref_command_cfg() -> UniformVelocityCommandCfg:
  """Create velocity command config supporting standing, forward, and omnidirectional gait."""
  return UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(4.0, 8.0),
    rel_standing_envs=0.1,
    rel_heading_envs=0.0,
    rel_forward_envs=0.6,
    heading_command=False,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.3, 1.0),
      lin_vel_y=(-0.3, 0.3),
      ang_vel_z=(-0.5, 0.5),
      heading=None,
    ),
  )
