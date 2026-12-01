"""Flat and raised-platform terrains matching CReF Table II and Fig. 3."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.color import brand_ramp

from cref_mjlab.terrains.stairs import _add_solid_box

_PLATFORM_GREEN = (0.25, 0.78, 0.48)
_FLOOR_GRAY = (0.45, 0.45, 0.45, 1.0)


@dataclass(kw_only=True)
class CReFFlatTerrainCfg(SubTerrainCfg):
  """Flat track along +X with spawn origin aligned to CReF obstacle tracks."""

  spawn_x: float = 1.2
  floor_depth: float = 1.5

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    size_x, size_y = self.size
    geom = _add_solid_box(body, 0.0, size_x, size_y, 0.0, self.floor_depth, _FLOOR_GRAY)
    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=[geom])


@dataclass(kw_only=True)
class CReFPlatformTerrainCfg(SubTerrainCfg):
  """Linear track along +X with raised platform(s) of configurable height."""

  platform_height_range: tuple[float, float] = (0.05, 0.40)
  """Min/max platform height (m), interpolated linearly by difficulty."""
  platform_length: float = 2.0
  """Length (m) of each raised platform along +X."""
  num_platforms: int = 2
  """Number of sequential raised platforms."""
  start_length: float = 2.5
  """Flat approach length (m) before the first platform."""
  gap_between_platforms: float = 2.2
  """Flat z=0 landing length (m) between platforms."""
  spawn_x: float = 1.2
  """Local X coordinate of robot spawn point on the start landing."""
  floor_depth: float = 1.5
  """Thickness (m) extending below z=0."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    size_x, size_y = self.size
    height = self.platform_height_range[0] + difficulty * (
      self.platform_height_range[1] - self.platform_height_range[0]
    )

    geometries: list[TerrainGeometry] = []
    x = min(self.start_length, size_x)
    geometries.append(
      _add_solid_box(body, 0.0, x, size_y, 0.0, self.floor_depth, _FLOOR_GRAY)
    )

    plat_rgba = brand_ramp(_PLATFORM_GREEN, min(1.0, height / 0.45))
    for idx in range(self.num_platforms):
      if x >= size_x:
        break
      plat_end = min(x + self.platform_length, size_x)
      geometries.append(
        _add_solid_box(body, x, plat_end, size_y, height, self.floor_depth, plat_rgba)
      )
      x = plat_end
      if x >= size_x:
        break
      land_end = (
        size_x if idx == self.num_platforms - 1 else min(x + self.gap_between_platforms, size_x)
      )
      geometries.append(
        _add_solid_box(body, x, land_end, size_y, 0.0, self.floor_depth, _FLOOR_GRAY)
      )
      x = land_end

    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)
