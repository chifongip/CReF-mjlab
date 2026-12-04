"""Depth, elevated raycast, lazy raycast, and selective sensing utilities for CReF."""

from cref_mjlab.sensors.depth_buffer import (
  DepthObservationTerm,
  make_front_depth_camera_cfg,
  normalize_depth_tensor,
)
from cref_mjlab.sensors.lazy_raycast import LazyRayCastSensor, LazyRayCastSensorCfg
from cref_mjlab.sensors.raycast_patterns import ElevatedGridPatternCfg
from cref_mjlab.sensors.selective_sense import (
  find_depth_obs_term,
  install_selective_depth_runtime,
  render_depth_selected_worlds,
)

__all__ = [
  "DepthObservationTerm",
  "ElevatedGridPatternCfg",
  "LazyRayCastSensor",
  "LazyRayCastSensorCfg",
  "find_depth_obs_term",
  "install_selective_depth_runtime",
  "make_front_depth_camera_cfg",
  "normalize_depth_tensor",
  "render_depth_selected_worlds",
]
