"""CReF training curriculum and Table II evaluation terrain configurations."""

from __future__ import annotations

from mjlab.terrains import BoxFlatTerrainCfg, TerrainEntityCfg, TerrainGeneratorCfg

from cref_mjlab.terrains.gap import CReFConcentricGapTerrainCfg, CReFGapTerrainCfg
from cref_mjlab.terrains.platform import (
  CReFConcentricPlatformTerrainCfg,
  CReFPlatformTerrainCfg,
)
from cref_mjlab.terrains.slope import CReFPyramidSlopeTerrainCfg
from cref_mjlab.terrains.stairs import (
  TILE_SIZE,
  TILE_SPACING,
  CReFPyramidStairsTerrainCfg,
  CReFStairsTerrainCfg,
)

EVAL_TERRAIN_SPECS: dict[str, dict[str, dict[str, float]]] = {
  "stairs": {
    "easy": {"riser": 0.10, "tread": 0.30},
    "medium": {"riser": 0.15, "tread": 0.30},
    "hard": {"riser": 0.20, "tread": 0.30},
    "ood": {"riser": 0.23, "tread": 0.30},
  },
  "gap": {
    "easy": {"width": 0.30},
    "medium": {"width": 0.50},
    "hard": {"width": 0.75},
    "ood": {"width": 0.80},
  },
  "platform": {
    "easy": {"height": 0.20},
    "medium": {"height": 0.30},
    "hard": {"height": 0.40},
    "ood": {"height": 0.43},
  },
}


def make_cref_train_terrain_cfg() -> TerrainEntityCfg:
  """Create omni-directional obstacle curriculum terrain grid matching RPL-mjlab & CReF Fig. 3.

  Uses 8 m x 8 m active square tiles with 1 m flat connectors (9 m x 9 m pitch)
  and a central 2 m x 2 m spawn platform across 10 continuous difficulty rows and
  7 equal columns (stairs_up, stairs_down, gap, platform, flat, slope_up, slope_down)
  so sustained flat walking, curved turns, and 2-15 deg slopes are trained alongside
  all four CReF obstacles.
  """
  pitch = TILE_SIZE + TILE_SPACING
  prop = 1.0 / 7.0
  generator_cfg = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=(pitch, pitch),
    border_width=2.0,
    border_height=1.0,
    num_rows=10,
    num_cols=7,
    color_scheme="height",
    sub_terrains={
      "stairs_up": CReFPyramidStairsTerrainCfg(
        proportion=prop,
        direction="up",
        riser_height_range=(0.02, 0.20),
        tread_depth=0.30,
      ),
      "stairs_down": CReFPyramidStairsTerrainCfg(
        proportion=prop,
        direction="down",
        riser_height_range=(0.02, 0.20),
        tread_depth=0.30,
      ),
      "gap": CReFConcentricGapTerrainCfg(
        proportion=prop,
        gap_width_range=(0.10, 0.75),
        num_gaps=2,
        landing_width=1.2,
      ),
      "platform": CReFConcentricPlatformTerrainCfg(
        proportion=prop,
        platform_height_range=(0.02, 0.40),
        ring_width=1.5,
      ),
      "flat": BoxFlatTerrainCfg(
        proportion=prop,
      ),
      "slope_up": CReFPyramidSlopeTerrainCfg(
        proportion=prop,
        direction="up",
        slope_angle_deg_range=(2.0, 15.0),
      ),
      "slope_down": CReFPyramidSlopeTerrainCfg(
        proportion=prop,
        direction="down",
        slope_angle_deg_range=(2.0, 15.0),
      ),
    },
  )
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=generator_cfg,
    max_init_terrain_level=1,
  )


def make_cref_eval_terrain_cfg(
  category: str,
  level: str,
  num_rows: int = 1,
  num_cols: int = 1,
) -> TerrainEntityCfg:
  """Create fixed-difficulty evaluation terrain for Table II / Table III / Fig. 4."""
  if category not in EVAL_TERRAIN_SPECS:
    raise ValueError(f"Unknown terrain category '{category}'. Expected one of {list(EVAL_TERRAIN_SPECS)}")
  if level not in EVAL_TERRAIN_SPECS[category]:
    raise ValueError(
      f"Unknown level '{level}' for '{category}'. Expected one of {list(EVAL_TERRAIN_SPECS[category])}"
    )

  spec = EVAL_TERRAIN_SPECS[category][level]
  if category == "stairs":
    sub = CReFStairsTerrainCfg(
      proportion=1.0,
      riser_height_range=(spec["riser"], spec["riser"]),
      tread_depth=spec["tread"],
      num_steps=8,
    )
  elif category == "gap":
    sub = CReFGapTerrainCfg(
      proportion=1.0,
      gap_width_range=(spec["width"], spec["width"]),
      num_gaps=2,
    )
  else:
    sub = CReFPlatformTerrainCfg(
      proportion=1.0,
      platform_height_range=(spec["height"], spec["height"]),
      num_platforms=2,
    )

  generator_cfg = TerrainGeneratorCfg(
    seed=123,
    curriculum=False,
    size=(14.0, 4.0),
    border_width=2.0,
    border_height=1.0,
    num_rows=num_rows,
    num_cols=num_cols,
    color_scheme="height",
    sub_terrains={f"{category}_{level}": sub},
  )
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=generator_cfg,
  )
