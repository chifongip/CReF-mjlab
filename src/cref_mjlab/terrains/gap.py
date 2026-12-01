"""Gap terrain matching CReF Table II and Fig. 3."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)

from cref_mjlab.terrains.stairs import _add_solid_box

_BRIDGE_GRAY = (0.38, 0.44, 0.52, 1.0)
_PIT_DARK = (0.18, 0.18, 0.20, 1.0)


@dataclass(kw_only=True)
class CReFGapTerrainCfg(SubTerrainCfg):
  """Linear track along +X with recessed gaps of configurable width."""

  gap_width_range: tuple[float, float] = (0.10, 0.75)
  """Min/max gap width (m), interpolated linearly by difficulty."""
  num_gaps: int = 2
  """Number of sequential gaps along +X."""
  start_length: float = 2.5
  """Flat approach length (m) before the first gap."""
  landing_length: float = 2.2
  """Flat landing length (m) between consecutive gaps."""
  gap_depth: float = 1.5
  """Depth (m) of the recessed pit below z=0."""
  spawn_x: float = 1.2
  """Local X coordinate of robot spawn point on the start landing."""
  floor_depth: float = 0.5
  """Thickness (m) below the pit floor."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    size_x, size_y = self.size
    gap_width = self.gap_width_range[0] + difficulty * (
      self.gap_width_range[1] - self.gap_width_range[0]
    )

    geometries: list[TerrainGeometry] = []
    # Continuous deep recessed pit floor spanning the full sub-terrain.
    pit_geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=(0.5 * size_x, 0.5 * size_y, -self.gap_depth - 0.5 * self.floor_depth),
      size=(0.5 * size_x, 0.5 * size_y, 0.5 * self.floor_depth),
    )
    geometries.append(TerrainGeometry(geom=pit_geom, color=_PIT_DARK))

    # Approach platform at z=0.
    x = min(self.start_length, size_x)
    geometries.append(
      _add_solid_box(body, 0.0, x, size_y, 0.0, self.gap_depth, _BRIDGE_GRAY)
    )

    for idx in range(self.num_gaps):
      x += gap_width
      if x >= size_x:
        break
      next_x = (
        size_x if idx == self.num_gaps - 1 else min(x + self.landing_length, size_x)
      )
      geometries.append(
        _add_solid_box(body, x, next_x, size_y, 0.0, self.gap_depth, _BRIDGE_GRAY)
      )
      x = next_x

    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)
