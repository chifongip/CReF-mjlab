"""CReF training curriculum and Table II evaluation terrain configurations."""

from __future__ import annotations

from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg

from cref_mjlab.terrains.gap import CReFGapTerrainCfg
from cref_mjlab.terrains.platform import CReFFlatTerrainCfg, CReFPlatformTerrainCfg
from cref_mjlab.terrains.stairs import CReFStairsTerrainCfg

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
  """Create curriculum terrain grid for CReF training (flat, stairs, gap, platform)."""
  generator_cfg = TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=(14.0, 4.0),
    border_width=2.0,
    border_height=1.0,
    num_rows=10,
    num_cols=4,
    color_scheme="height",
    sub_terrains={
      "flat": CReFFlatTerrainCfg(proportion=0.15),
      "stairs": CReFStairsTerrainCfg(
        proportion=0.35,
        riser_height_range=(0.04, 0.20),
        tread_depth=0.30,
        num_steps=8,
      ),
      "gap": CReFGapTerrainCfg(
        proportion=0.25,
        gap_width_range=(0.10, 0.75),
        num_gaps=2,
      ),
      "platform": CReFPlatformTerrainCfg(
        proportion=0.25,
        platform_height_range=(0.05, 0.40),
        num_platforms=2,
      ),
    },
  )
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=generator_cfg,
    max_init_terrain_level=5,
  )


CREF_TRAIN_TERRAIN_CFG = make_cref_train_terrain_cfg()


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
