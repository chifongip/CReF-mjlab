"""Linear up-and-down stair terrains matching CReF Table II and Fig. 3."""

from __future__ import annotations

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

_STAIR_BLUE = (0.20, 0.45, 0.95)
_FLOOR_GRAY = (0.45, 0.45, 0.45, 1.0)

TILE_SIZE: float = 8.0
TILE_SPACING: float = 1.0
PLATFORM_SIZE: float = 2.0


def add_box_xy(
  body: mujoco.MjsBody,
  low_xy: tuple[float, float],
  high_xy: tuple[float, float],
  z_bot: float,
  z_top: float,
  rgba: tuple[float, float, float, float],
) -> TerrainGeometry:
  """Add an axis-aligned solid box spanning [low_xy, high_xy] x [z_bot, z_top]."""
  lx = max(1e-4, high_xy[0] - low_xy[0])
  ly = max(1e-4, high_xy[1] - low_xy[1])
  lz = max(1e-4, z_top - z_bot)
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(
      0.5 * (low_xy[0] + high_xy[0]),
      0.5 * (low_xy[1] + high_xy[1]),
      0.5 * (z_bot + z_top),
    ),
    size=(0.5 * lx, 0.5 * ly, 0.5 * lz),
  )
  return TerrainGeometry(geom=geom, color=rgba)


def add_square_ring(
  body: mujoco.MjsBody,
  outer_low: float,
  outer_high: float,
  inner_low: float,
  inner_high: float,
  z_bot: float,
  z_top: float,
  rgba: tuple[float, float, float, float],
) -> list[TerrainGeometry]:
  """Build a hollow square ring [outer_low, outer_high]^2 \\ [inner_low, inner_high]^2."""
  strips = (
    ((outer_low, outer_low), (inner_low, outer_high)),
    ((inner_high, outer_low), (outer_high, outer_high)),
    ((inner_low, outer_low), (inner_high, inner_low)),
    ((inner_low, inner_high), (inner_high, outer_high)),
  )
  return [add_box_xy(body, lo, hi, z_bot, z_top, rgba) for lo, hi in strips]


def add_tile_connectors(
  body: mujoco.MjsBody,
  tile_size: float,
  tile_spacing: float,
  floor_depth: float,
) -> list[TerrainGeometry]:
  """Add RPL-mjlab-style flat connectors along the +X and +Y tile borders."""
  if tile_spacing <= 0.0:
    return []
  pitch = tile_size + tile_spacing
  return [
    add_box_xy(body, (tile_size, 0.0), (pitch, pitch), -floor_depth, 0.0, _FLOOR_GRAY),
    add_box_xy(body, (0.0, tile_size), (tile_size, pitch), -floor_depth, 0.0, _FLOOR_GRAY),
  ]


@dataclass(frozen=True)
class StairStepMetadata:
  """Exact geometry of a single stair tread for foothold distribution analysis."""

  x_start: float
  x_end: float
  z_top: float
  direction: str  # "ascending" | "descending" | "landing"


@dataclass(kw_only=True)
class CReFStairsTerrainCfg(SubTerrainCfg):
  """Linear ascending-then-descending stair track along +X."""

  riser_height_range: tuple[float, float] = (0.02, 0.20)
  """Min/max riser height (m), interpolated linearly by difficulty."""
  tread_depth: float = 0.30
  """Tread depth (m) per step (30 cm in Table II)."""
  num_steps: int = 8
  """Number of ascending steps (and matching descending steps)."""
  start_length: float = 2.5
  """Flat approach platform length (m) before the first step."""
  top_length: float = 1.5
  """Top flat landing length (m) between ascent and descent."""
  spawn_x: float = 1.2
  """Local X coordinate of robot spawn point on the start landing."""
  floor_depth: float = 1.5
  """Thickness (m) extending below z=0 to keep all stair boxes solid."""

  def compute_steps(self, difficulty: float) -> tuple[float, list[StairStepMetadata]]:
    """Compute exact riser height and step metadata for a given difficulty."""
    riser = self.riser_height_range[0] + difficulty * (
      self.riser_height_range[1] - self.riser_height_range[0]
    )
    steps: list[StairStepMetadata] = []
    x = self.start_length

    # Ascending steps: step k (0..num_steps-1) rises to (k+1) * riser.
    for k in range(self.num_steps):
      x_next = x + self.tread_depth
      steps.append(
        StairStepMetadata(
          x_start=x, x_end=x_next, z_top=(k + 1) * riser, direction="ascending"
        )
      )
      x = x_next

    # Top landing at peak height.
    peak_z = self.num_steps * riser
    steps.append(
      StairStepMetadata(
        x_start=x, x_end=x + self.top_length, z_top=peak_z, direction="landing"
      )
    )
    x += self.top_length

    # Descending steps: step k (0..num_steps-1) steps down from peak_z - (k+1)*riser.
    for k in range(self.num_steps):
      x_next = x + self.tread_depth
      z_top = max(0.0, peak_z - (k + 1) * riser)
      steps.append(
        StairStepMetadata(
          x_start=x, x_end=x_next, z_top=z_top, direction="descending"
        )
      )
      x = x_next

    return riser, steps

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del rng
    body = spec.body("terrain")
    size_x, size_y = self.size
    _, steps = self.compute_steps(difficulty)

    geometries: list[TerrainGeometry] = []
    # Start flat landing.
    geometries.append(
      add_box_xy(
        body, (0.0, 0.0), (self.start_length, size_y), -self.floor_depth, 0.0, _FLOOR_GRAY
      )
    )

    peak_z = max((s.z_top for s in steps), default=1.0)
    denom = max(peak_z, 1e-4)
    for step in steps:
      if step.x_start >= size_x:
        break
      x_end = min(step.x_end, size_x)
      rgba = (
        brand_ramp(_STAIR_BLUE, step.z_top / denom)
        if step.z_top > 0.0
        else _FLOOR_GRAY
      )
      geometries.append(
        add_box_xy(
          body, (step.x_start, 0.0), (x_end, size_y), -self.floor_depth, step.z_top, rgba
        )
      )

    # Exit flat landing filling the remainder of size_x.
    last_x = steps[-1].x_end if steps else self.start_length
    if last_x < size_x:
      geometries.append(
        add_box_xy(
          body, (last_x, 0.0), (size_x, size_y), -self.floor_depth, 0.0, _FLOOR_GRAY
        )
      )

    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)


@dataclass(kw_only=True)
class CReFPyramidStairsTerrainCfg(SubTerrainCfg):
  """Omni-directional 4-sided pyramid stairs matching RPL-mjlab & CReF Fig. 3.

  Spawns the robot on a central ``platform_size x platform_size`` flat landing
  surrounded on all 4 sides by stairs ascending outward (``direction="up"``) or
  descending outward (``direction="down"``), framed by flat ``tile_spacing``
  connectors matching ``RPL-mjlab/terrains/simplified.py``.
  """

  direction: Literal["up", "down"] = "up"
  """Outward travel direction from the central spawn platform."""
  riser_height_range: tuple[float, float] = (0.02, 0.20)
  """Min/max riser height (m), interpolated linearly by difficulty."""
  tread_depth: float = 0.30
  """Tread depth (m) per step (30 cm in Table II)."""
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
    riser = self.riser_height_range[0] + difficulty * (
      self.riser_height_range[1] - self.riser_height_range[0]
    )
    count = max(1, int(round((self.tile_size - self.platform_size) / (2.0 * self.tread_depth))))
    peak = count * riser
    geometries: list[TerrainGeometry] = []

    if self.direction == "down":
      # Raised pyramid: center at +peak descending outward to z=0 at the outer rim.
      floor = -self.floor_depth
      denom = max(peak, 1e-4)
      for i in range(count + 1):
        low = i * self.tread_depth
        high = self.tile_size - low
        z_top = i * riser
        z_bot = floor if i == 0 else (i - 1) * riser
        rgba = brand_ramp(_STAIR_BLUE, z_top / denom) if i > 0 else _FLOOR_GRAY
        geometries.append(add_box_xy(body, (low, low), (high, high), z_bot, z_top, rgba))
      center_z = peak
    else:
      # Recessed pyramid: center at -peak ascending outward to z=0 at the outer rim.
      floor = -peak - self.floor_depth
      denom = max(peak, 1e-4)
      for i in range(count):
        low = i * self.tread_depth
        high = self.tile_size - low
        inner_low = low + self.tread_depth
        inner_high = high - self.tread_depth
        z_top = -i * riser
        rgba = brand_ramp(_STAIR_BLUE, (peak + z_top) / denom) if i > 0 else _FLOOR_GRAY
        geometries.extend(
          add_square_ring(body, low, high, inner_low, inner_high, floor, z_top, rgba)
        )
      inset = count * self.tread_depth
      geometries.append(
        add_box_xy(
          body,
          (inset, inset),
          (self.tile_size - inset, self.tile_size - inset),
          floor,
          -peak,
          _FLOOR_GRAY,
        )
      )
      center_z = -peak

    geometries.extend(
      add_tile_connectors(body, self.tile_size, self.tile_spacing, self.floor_depth)
    )
    center = 0.5 * self.tile_size
    origin = np.array([center, center, center_z], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)
