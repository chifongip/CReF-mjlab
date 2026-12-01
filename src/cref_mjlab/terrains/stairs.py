"""Linear up-and-down stair terrains matching CReF Table II and Fig. 3."""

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

_STAIR_BLUE = (0.20, 0.45, 0.95)
_FLOOR_GRAY = (0.45, 0.45, 0.45, 1.0)


@dataclass(frozen=True)
class StairStepMetadata:
  """Exact geometry of a single stair tread for foothold distribution analysis."""

  x_start: float
  x_end: float
  z_top: float
  direction: str  # "ascending" | "descending" | "landing"


def _add_solid_box(
  body: mujoco.MjsBody,
  x_start: float,
  x_end: float,
  width_y: float,
  z_top: float,
  floor_depth: float,
  rgba: tuple[float, float, float, float],
) -> TerrainGeometry:
  length_x = max(1e-4, x_end - x_start)
  height_z = max(1e-4, z_top + floor_depth)
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(0.5 * (x_start + x_end), 0.5 * width_y, 0.5 * (z_top - floor_depth)),
    size=(0.5 * length_x, 0.5 * width_y, 0.5 * height_z),
  )
  return TerrainGeometry(geom=geom, color=rgba)


@dataclass(kw_only=True)
class CReFStairsTerrainCfg(SubTerrainCfg):
  """Linear ascending-then-descending stair track along +X."""

  riser_height_range: tuple[float, float] = (0.04, 0.20)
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
      _add_solid_box(
        body, 0.0, self.start_length, size_y, 0.0, self.floor_depth, _FLOOR_GRAY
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
        _add_solid_box(
          body, step.x_start, x_end, size_y, step.z_top, self.floor_depth, rgba
        )
      )

    # Exit flat landing filling the remainder of size_x.
    last_x = steps[-1].x_end if steps else self.start_length
    if last_x < size_x:
      geometries.append(
        _add_solid_box(
          body, last_x, size_x, size_y, 0.0, self.floor_depth, _FLOOR_GRAY
        )
      )

    origin = np.array([self.spawn_x, 0.5 * size_y, 0.0], dtype=np.float64)
    return TerrainOutput(origin=origin, geometries=geometries)
