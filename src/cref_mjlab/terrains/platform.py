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

from cref_mjlab.terrains.stairs import (
  PLATFORM_SIZE,
  TILE_SIZE,
  TILE_SPACING,
  add_box_xy,
  add_square_ring,
  add_tile_connectors,
)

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
    geom = add_box_xy(body, (0.0, 0.0), (size_x, size_y), -self.floor_depth, 0.0, _FLOOR_GRAY)
    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=[geom])


@dataclass(kw_only=True)
class CReFPlatformTerrainCfg(SubTerrainCfg):
  """Linear track along +X with raised platform(s) of configurable height."""

  platform_height_range: tuple[float, float] = (0.02, 0.40)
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
      add_box_xy(body, (0.0, 0.0), (x, size_y), -self.floor_depth, 0.0, _FLOOR_GRAY)
    )

    plat_rgba = brand_ramp(_PLATFORM_GREEN, min(1.0, height / 0.45))
    for idx in range(self.num_platforms):
      if x >= size_x:
        break
      plat_end = min(x + self.platform_length, size_x)
      geometries.append(
        add_box_xy(body, (x, 0.0), (plat_end, size_y), -self.floor_depth, height, plat_rgba)
      )
      x = plat_end
      if x >= size_x:
        break
      land_end = (
        size_x if idx == self.num_platforms - 1 else min(x + self.gap_between_platforms, size_x)
      )
      geometries.append(
        add_box_xy(body, (x, 0.0), (land_end, size_y), -self.floor_depth, 0.0, _FLOOR_GRAY)
      )
      x = land_end

    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class CReFSquareFlatTerrainCfg(SubTerrainCfg):
  """Flat omni-directional square tile matching RPL-mjlab's 8 m + 1 m tile pitch."""

  tile_size: float = TILE_SIZE
  tile_spacing: float = TILE_SPACING
  floor_depth: float = 0.5

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    pitch = self.tile_size + self.tile_spacing
    geom = add_box_xy(body, (0.0, 0.0), (pitch, pitch), -self.floor_depth, 0.0, _FLOOR_GRAY)
    center = 0.5 * self.tile_size
    origin = np.array([center, center, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=[geom])


@dataclass(kw_only=True)
class CReFConcentricPlatformTerrainCfg(SubTerrainCfg):
  """Omni-directional square tile with a concentric raised platform ring.

  Spawns at z=0 on the central ``platform_size x platform_size`` square surrounded
  by a raised ring of width ``ring_width`` and height ``platform_height_range``,
  followed by a z=0 outer landing — training both step-up and step-down in every
  direction.
  """

  platform_height_range: tuple[float, float] = (0.02, 0.40)
  """Min/max raised platform height (m), interpolated linearly by difficulty."""
  ring_width: float = 1.5
  """Radial width (m) of the concentric raised platform ring."""
  tile_size: float = TILE_SIZE
  """Active square obstacle tile size (m)."""
  tile_spacing: float = TILE_SPACING
  """Flat connector strip width (m) along +X and +Y borders."""
  platform_size: float = PLATFORM_SIZE
  """Central flat spawn platform side length (m)."""
  floor_depth: float = 0.5
  """Solid floor thickness (m) below z=0."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    height = self.platform_height_range[0] + difficulty * (
      self.platform_height_range[1] - self.platform_height_range[0]
    )
    center = 0.5 * self.tile_size
    r_in = 0.5 * self.platform_size
    r_out = min(r_in + self.ring_width, center)

    geometries: list[TerrainGeometry] = [
      add_box_xy(
        body,
        (0.0, 0.0),
        (self.tile_size, self.tile_size),
        -self.floor_depth,
        0.0,
        _FLOOR_GRAY,
      ),
    ]
    if height > 0.0 and r_out > r_in:
      plat_rgba = brand_ramp(_PLATFORM_GREEN, min(1.0, height / 0.45))
      geometries.extend(
        add_square_ring(
          body,
          center - r_out,
          center + r_out,
          center - r_in,
          center + r_in,
          0.0,
          height,
          plat_rgba,
        )
      )

    geometries.extend(
      add_tile_connectors(body, self.tile_size, self.tile_spacing, self.floor_depth)
    )
    origin = np.array([center, center, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)
