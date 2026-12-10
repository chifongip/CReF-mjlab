"""Parametric terrains and evaluation grids matching CReF (Table II & Fig. 3)."""

from cref_mjlab.terrains.config import (
  make_cref_eval_terrain_cfg,
  make_cref_train_terrain_cfg,
)
from cref_mjlab.terrains.gap import CReFConcentricGapTerrainCfg, CReFGapTerrainCfg
from cref_mjlab.terrains.platform import (
  CReFConcentricPlatformTerrainCfg,
  CReFFlatTerrainCfg,
  CReFPlatformTerrainCfg,
  CReFSquareFlatTerrainCfg,
)
from cref_mjlab.terrains.slope import CReFPyramidSlopeTerrainCfg
from cref_mjlab.terrains.stairs import (
  PLATFORM_SIZE,
  TILE_SIZE,
  TILE_SPACING,
  CReFPyramidStairsTerrainCfg,
  CReFStairsTerrainCfg,
  StairStepMetadata,
)

__all__ = [
  "CReFConcentricGapTerrainCfg",
  "CReFConcentricPlatformTerrainCfg",
  "CReFFlatTerrainCfg",
  "CReFGapTerrainCfg",
  "CReFPlatformTerrainCfg",
  "CReFPyramidSlopeTerrainCfg",
  "CReFPyramidStairsTerrainCfg",
  "CReFSquareFlatTerrainCfg",
  "CReFStairsTerrainCfg",
  "PLATFORM_SIZE",
  "StairStepMetadata",
  "TILE_SIZE",
  "TILE_SPACING",
  "make_cref_eval_terrain_cfg",
  "make_cref_train_terrain_cfg",
]
