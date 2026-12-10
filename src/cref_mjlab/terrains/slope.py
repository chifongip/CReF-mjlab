"""Omni-directional 4-sided pyramid slope terrains matching CReF tile geometry."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Literal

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
  add_tile_connectors,
)

_SLOPE_TEAL = (0.15, 0.72, 0.65)
_FLOOR_GRAY = (0.45, 0.45, 0.45, 1.0)


def _add_trapezoid_prism(
  spec: mujoco.MjSpec,
  body: mujoco.MjsBody,
  top_quad: tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
  ],
  z_bot: float,
  rgba: tuple[float, float, float, float],
) -> TerrainGeometry:
  """Add a strictly convex 8-vertex trapezoidal ramp prism with outward CCW triangles."""
  verts: list[float] = []
  for x, y, z in top_quad:
    verts.extend((x, y, z))
  for x, y, _ in top_quad:
    verts.extend((x, y, z_bot))

  faces = [
    # Top planar ramp face (+Z outward)
    0, 1, 2,
    0, 2, 3,
    # Bottom face (-Z outward)
    4, 6, 5,
    4, 7, 6,
    # Four vertical side walls (outward normals)
    0, 4, 5,
    0, 5, 1,
    1, 5, 6,
    1, 6, 2,
    2, 6, 7,
    2, 7, 3,
    3, 7, 4,
    3, 4, 0,
  ]
  mesh_name = f"slope_prism_{uuid.uuid4().hex}"
  spec.add_mesh(name=mesh_name, uservert=verts, userface=faces)
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=mesh_name,
    pos=(0.0, 0.0, 0.0),
  )
  return TerrainGeometry(geom=geom, color=rgba)


@dataclass(kw_only=True)
class CReFPyramidSlopeTerrainCfg(SubTerrainCfg):
  """Omni-directional 4-sided smooth pyramid slope matching CReF 9 m tile pitch.

  Spawns the robot on a central ``platform_size x platform_size`` flat landing
  surrounded on all 4 sides by exact planar ramps ascending outward
  (``direction="up"``) or descending outward (``direction="down"``) to ``z = 0.0``
  at the outer rim, framed by flat ``tile_spacing`` connectors.
  """

  direction: Literal["up", "down"] = "up"
  """Outward travel direction from the central spawn platform."""
  slope_angle_deg_range: tuple[float, float] = (2.0, 15.0)
  """Min/max ramp incline angle in degrees, interpolated linearly by difficulty."""
  tile_size: float = TILE_SIZE
  """Active square obstacle tile size (m)."""
  tile_spacing: float = TILE_SPACING
  """Flat connector strip width (m) along +X and +Y borders."""
  platform_size: float = PLATFORM_SIZE
  """Central flat spawn platform side length (m)."""
  floor_depth: float = 0.5
  """Solid base thickness (m) below the lowest surface."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    angle_deg = self.slope_angle_deg_range[0] + difficulty * (
      self.slope_angle_deg_range[1] - self.slope_angle_deg_range[0]
    )
    run_m = 0.5 * (self.tile_size - self.platform_size)
    peak = run_m * math.tan(math.radians(angle_deg))

    center_z = peak if self.direction == "down" else -peak
    z_bot = min(center_z, 0.0) - self.floor_depth

    in_lo = 0.5 * (self.tile_size - self.platform_size)
    in_hi = in_lo + self.platform_size
    out_lo = 0.0
    out_hi = self.tile_size

    shade = max(0.25, min(1.0, angle_deg / max(self.slope_angle_deg_range[1], 1e-4)))
    ramp_rgba = brand_ramp(_SLOPE_TEAL, shade)

    geometries: list[TerrainGeometry] = [
      # Central flat spawn landing.
      add_box_xy(body, (in_lo, in_lo), (in_hi, in_hi), z_bot, center_z, _FLOOR_GRAY),
      # +X ramp face (CCW top quad).
      _add_trapezoid_prism(
        spec,
        body,
        (
          (in_hi, in_lo, center_z),
          (out_hi, out_lo, 0.0),
          (out_hi, out_hi, 0.0),
          (in_hi, in_hi, center_z),
        ),
        z_bot,
        ramp_rgba,
      ),
      # -X ramp face (CCW top quad).
      _add_trapezoid_prism(
        spec,
        body,
        (
          (out_lo, out_lo, 0.0),
          (in_lo, in_lo, center_z),
          (in_lo, in_hi, center_z),
          (out_lo, out_hi, 0.0),
        ),
        z_bot,
        ramp_rgba,
      ),
      # +Y ramp face (CCW top quad).
      _add_trapezoid_prism(
        spec,
        body,
        (
          (in_lo, in_hi, center_z),
          (in_hi, in_hi, center_z),
          (out_hi, out_hi, 0.0),
          (out_lo, out_hi, 0.0),
        ),
        z_bot,
        ramp_rgba,
      ),
      # -Y ramp face (CCW top quad).
      _add_trapezoid_prism(
        spec,
        body,
        (
          (out_lo, out_lo, 0.0),
          (out_hi, out_lo, 0.0),
          (in_hi, in_lo, center_z),
          (in_lo, in_lo, center_z),
        ),
        z_bot,
        ramp_rgba,
      ),
    ]
    geometries.extend(
      add_tile_connectors(body, self.tile_size, self.tile_spacing, self.floor_depth)
    )

    origin = np.array([0.5 * self.tile_size, 0.5 * self.tile_size, center_z], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)
