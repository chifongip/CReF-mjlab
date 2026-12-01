"""Tests for parametric CReF stair, gap, and platform terrain geometries."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from mjlab.terrains import TerrainGenerator

from cref_mjlab.terrains import (
  CReFGapTerrainCfg,
  CReFPlatformTerrainCfg,
  CReFStairsTerrainCfg,
  make_cref_eval_terrain_cfg,
  make_cref_train_terrain_cfg,
)


def _raycast_z(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float) -> float:
  pnt = np.array([x, y, 5.0], dtype=np.float64)
  vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  geomid = np.zeros(1, dtype=np.int32)
  dist = mujoco.mj_ray(model, data, pnt, vec, None, 1, -1, geomid)
  assert dist >= 0.0, f"Ray missed at ({x}, {y})"
  return float(5.0 - dist)


@pytest.mark.parametrize("level,expected_riser", [("easy", 0.10), ("medium", 0.15), ("hard", 0.20), ("ood", 0.23)])
def test_stair_terrain_exact_steps(level: str, expected_riser: float) -> None:
  cfg = make_cref_eval_terrain_cfg("stairs", level)
  assert cfg.terrain_generator is not None
  gen = TerrainGenerator(cfg.terrain_generator, device="cpu")
  spec = mujoco.MjSpec()
  gen.compile(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  origin = gen.terrain_origins[0, 0]
  sub_cfg = next(iter(cfg.terrain_generator.sub_terrains.values()))
  assert isinstance(sub_cfg, CReFStairsTerrainCfg)
  corner_x = origin[0] - sub_cfg.spawn_x
  y_mid = origin[1]

  riser, steps = sub_cfg.compute_steps(0.0)
  assert riser == pytest.approx(expected_riser)

  # Spawn landing should be at z=0.0.
  assert _raycast_z(model, data, origin[0], y_mid) == pytest.approx(0.0, abs=1e-4)

  # Sample midpoint of each ascending, top-landing, and descending step.
  for step in steps:
    x_mid = corner_x + 0.5 * (step.x_start + step.x_end)
    z_hit = _raycast_z(model, data, x_mid, y_mid)
    assert z_hit == pytest.approx(step.z_top, abs=1e-4)


@pytest.mark.parametrize("level,expected_width", [("easy", 0.30), ("medium", 0.50), ("hard", 0.75), ("ood", 0.80)])
def test_gap_terrain_width_and_recess(level: str, expected_width: float) -> None:
  cfg = make_cref_eval_terrain_cfg("gap", level)
  assert cfg.terrain_generator is not None
  gen = TerrainGenerator(cfg.terrain_generator, device="cpu")
  spec = mujoco.MjSpec()
  gen.compile(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  origin = gen.terrain_origins[0, 0]
  sub_cfg = next(iter(cfg.terrain_generator.sub_terrains.values()))
  assert isinstance(sub_cfg, CReFGapTerrainCfg)
  corner_x = origin[0] - sub_cfg.spawn_x
  y_mid = origin[1]

  # Approach at z=0, gap center at -gap_depth, landing back at z=0.
  assert _raycast_z(model, data, corner_x + 1.0, y_mid) == pytest.approx(0.0, abs=1e-4)
  gap_mid_x = corner_x + sub_cfg.start_length + 0.5 * expected_width
  assert _raycast_z(model, data, gap_mid_x, y_mid) == pytest.approx(-sub_cfg.gap_depth, abs=1e-4)
  after_gap_x = corner_x + sub_cfg.start_length + expected_width + 0.5
  assert _raycast_z(model, data, after_gap_x, y_mid) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("level,expected_height", [("easy", 0.20), ("medium", 0.30), ("hard", 0.40), ("ood", 0.43)])
def test_platform_terrain_height(level: str, expected_height: float) -> None:
  cfg = make_cref_eval_terrain_cfg("platform", level)
  assert cfg.terrain_generator is not None
  gen = TerrainGenerator(cfg.terrain_generator, device="cpu")
  spec = mujoco.MjSpec()
  gen.compile(spec)
  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  origin = gen.terrain_origins[0, 0]
  sub_cfg = next(iter(cfg.terrain_generator.sub_terrains.values()))
  assert isinstance(sub_cfg, CReFPlatformTerrainCfg)
  corner_x = origin[0] - sub_cfg.spawn_x
  y_mid = origin[1]

  plat_mid_x = corner_x + sub_cfg.start_length + 0.5 * sub_cfg.platform_length
  assert _raycast_z(model, data, plat_mid_x, y_mid) == pytest.approx(expected_height, abs=1e-4)


def test_train_curriculum_terrain_compiles() -> None:
  cfg = make_cref_train_terrain_cfg()
  assert cfg.terrain_generator is not None
  gen = TerrainGenerator(cfg.terrain_generator, device="cpu")
  spec = mujoco.MjSpec()
  gen.compile(spec)
  assert gen.terrain_origins.shape == (10, 4, 3)
