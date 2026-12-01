"""Parametric terrains and evaluation grids matching CReF (Table II & Fig. 3)."""

from cref_mjlab.terrains.config import (
  CREF_TRAIN_TERRAIN_CFG,
  make_cref_eval_terrain_cfg,
  make_cref_train_terrain_cfg,
)
from cref_mjlab.terrains.gap import CReFGapTerrainCfg
from cref_mjlab.terrains.platform import CReFFlatTerrainCfg, CReFPlatformTerrainCfg
from cref_mjlab.terrains.stairs import CReFStairsTerrainCfg, StairStepMetadata

__all__ = [
  "CREF_TRAIN_TERRAIN_CFG",
  "CReFFlatTerrainCfg",
  "CReFGapTerrainCfg",
  "CReFPlatformTerrainCfg",
  "CReFStairsTerrainCfg",
  "StairStepMetadata",
  "make_cref_eval_terrain_cfg",
  "make_cref_train_terrain_cfg",
]
