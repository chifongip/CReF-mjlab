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


def test_train_curriculum_terrain_compiles_and_is_omnidirectional() -> None:
  cfg = make_cref_train_terrain_cfg()
  assert cfg.terrain_generator is not None
  assert cfg.max_init_terrain_level == 1
  assert "flat" in cfg.terrain_generator.sub_terrains
  assert "slope_up" in cfg.terrain_generator.sub_terrains
  assert "slope_down" in cfg.terrain_generator.sub_terrains
  gen = TerrainGenerator(cfg.terrain_generator, device="cpu")
  spec = mujoco.MjSpec()
  gen.compile(spec)
  assert gen.terrain_origins.shape == (10, 7, 3)

  model = spec.compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  # Inspect lowest difficulty row (row 0 -> difficulty=0.0) across all 4 obstacle columns:
  # col 0: stairs_up (0.02m), col 1: stairs_down (0.02m),
  # col 2: gap (0.10m), col 3: platform (0.02m).
  cardinals = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))

  o_up0 = gen.terrain_origins[0, 0]
  assert o_up0[2] == pytest.approx(-0.20, abs=1e-4)
  assert _raycast_z(model, data, o_up0[0] + 1.15, o_up0[1]) == pytest.approx(-0.18, abs=1e-4)

  o_down0 = gen.terrain_origins[0, 1]
  assert o_down0[2] == pytest.approx(0.20, abs=1e-4)
  assert _raycast_z(model, data, o_down0[0] + 1.15, o_down0[1]) == pytest.approx(0.18, abs=1e-4)

  o_gap0 = gen.terrain_origins[0, 2]
  assert _raycast_z(model, data, o_gap0[0] + 1.05, o_gap0[1]) == pytest.approx(-1.5, abs=1e-4)
  assert _raycast_z(model, data, o_gap0[0] + 1.20, o_gap0[1]) == pytest.approx(0.0, abs=1e-4)

  o_plat0 = gen.terrain_origins[0, 3]
  assert _raycast_z(model, data, o_plat0[0] + 1.75, o_plat0[1]) == pytest.approx(0.02, abs=1e-4)

  # Inspect highest difficulty row (row 9 -> difficulty=1.0) across all 4 obstacle columns:
  # col 0: stairs_up (0.20m), col 1: stairs_down (0.20m),
  # col 2: gap (0.75m), col 3: platform (0.40m).

  # col 0: recessed pyramid stairs ascending outward from center (z=-2.0m) in all 4 directions.
  o_up = gen.terrain_origins[9, 0]
  assert o_up[2] == pytest.approx(-2.0, abs=1e-4)
  assert _raycast_z(model, data, o_up[0], o_up[1]) == pytest.approx(-2.0, abs=1e-4)
  for dx, dy in cardinals:
    # Step 1 midpoint is at r = 1.0 + 0.15 = 1.15m from center -> z = -1.8m.
    assert _raycast_z(model, data, o_up[0] + 1.15 * dx, o_up[1] + 1.15 * dy) == pytest.approx(
      -1.8, abs=1e-4
    )
    # Outer rim midpoint is at r = 3.85m -> z = 0.0m.
    assert _raycast_z(model, data, o_up[0] + 3.85 * dx, o_up[1] + 3.85 * dy) == pytest.approx(
      0.0, abs=1e-4
    )

  # col 1: raised pyramid stairs descending outward from center (z=+2.0m) in all 4 directions.
  o_down = gen.terrain_origins[9, 1]
  assert o_down[2] == pytest.approx(2.0, abs=1e-4)
  assert _raycast_z(model, data, o_down[0], o_down[1]) == pytest.approx(2.0, abs=1e-4)
  for dx, dy in cardinals:
    assert _raycast_z(model, data, o_down[0] + 1.15 * dx, o_down[1] + 1.15 * dy) == pytest.approx(
      1.8, abs=1e-4
    )
    assert _raycast_z(model, data, o_down[0] + 3.85 * dx, o_down[1] + 3.85 * dy) == pytest.approx(
      0.0, abs=1e-4
    )

  # col 2: concentric moat gaps (width=0.75m, recessed pit z=-1.5m) in all 4 directions.
  o_gap = gen.terrain_origins[9, 2]
  assert _raycast_z(model, data, o_gap[0], o_gap[1]) == pytest.approx(0.0, abs=1e-4)
  for dx, dy in cardinals:
    # First gap center at r = 1.0 + 0.375 = 1.375m -> z = -1.5m.
    assert _raycast_z(model, data, o_gap[0] + 1.375 * dx, o_gap[1] + 1.375 * dy) == pytest.approx(
      -1.5, abs=1e-4
    )
    # Landing ring center at r = 1.75 + 0.6 = 2.35m -> z = 0.0m.
    assert _raycast_z(model, data, o_gap[0] + 2.35 * dx, o_gap[1] + 2.35 * dy) == pytest.approx(
      0.0, abs=1e-4
    )
    # Second gap center at r = 2.95 + 0.375 = 3.325m -> z = -1.5m.
    assert _raycast_z(model, data, o_gap[0] + 3.325 * dx, o_gap[1] + 3.325 * dy) == pytest.approx(
      -1.5, abs=1e-4
    )

  # col 3: concentric raised platform ring (height=0.40m, r in [1.0, 2.5]) in all 4 directions.
  o_plat = gen.terrain_origins[9, 3]
  assert _raycast_z(model, data, o_plat[0], o_plat[1]) == pytest.approx(0.0, abs=1e-4)
  for dx, dy in cardinals:
    assert _raycast_z(model, data, o_plat[0] + 1.75 * dx, o_plat[1] + 1.75 * dy) == pytest.approx(
      0.40, abs=1e-4
    )
    assert _raycast_z(model, data, o_plat[0] + 3.25 * dx, o_plat[1] + 3.25 * dy) == pytest.approx(
      0.0, abs=1e-4
    )

  # col 4: dedicated flat tile at z=0.0 across all rows.
  for row in (0, 9):
    o_flat = gen.terrain_origins[row, 4]
    assert o_flat[2] == pytest.approx(0.0, abs=1e-4)
    assert _raycast_z(model, data, o_flat[0], o_flat[1]) == pytest.approx(0.0, abs=1e-4)
    assert _raycast_z(model, data, o_flat[0] + 3.0, o_flat[1]) == pytest.approx(0.0, abs=1e-4)

  # col 5 (slope_up) and col 6 (slope_down): smooth 4-sided pyramid ramps (2 deg at row 0, 15 deg at row 9).
  import math

  for row, angle_deg in ((0, 2.0), (9, 15.0)):
    peak = 3.0 * math.tan(math.radians(angle_deg))
    o_su = gen.terrain_origins[row, 5]
    assert o_su[2] == pytest.approx(-peak, abs=1e-4)
    assert _raycast_z(model, data, o_su[0], o_su[1]) == pytest.approx(-peak, abs=1e-4)
    o_sd = gen.terrain_origins[row, 6]
    assert o_sd[2] == pytest.approx(peak, abs=1e-4)
    assert _raycast_z(model, data, o_sd[0], o_sd[1]) == pytest.approx(peak, abs=1e-4)
    for dx, dy in cardinals:
      # Midpoint of 3.0 m ramp is at r = 1.0 + 1.5 = 2.5 m from center -> z = +-0.5 * peak.
      assert _raycast_z(model, data, o_su[0] + 2.5 * dx, o_su[1] + 2.5 * dy) == pytest.approx(
        -0.5 * peak, abs=1e-3
      )
      assert _raycast_z(model, data, o_sd[0] + 2.5 * dx, o_sd[1] + 2.5 * dy) == pytest.approx(
        0.5 * peak, abs=1e-3
      )


def test_cref_terrain_levels_vel_caps_promotion_and_demotion() -> None:
  from types import SimpleNamespace

  import torch
  from mjlab.tasks.velocity.mdp import UniformVelocityCommand

  from cref_mjlab.mdp.curriculums import cref_terrain_levels_vel

  class _MockCmd(UniformVelocityCommand):
    def __init__(self) -> None:
      self.episode_start_pos_w = torch.zeros(5, 2)
      self.commanded_displacement_w = torch.tensor(
        [[12.0, 0.0], [12.0, 0.0], [12.0, 0.0], [0.2, 0.0], [12.0, 0.0]]
      )
      self.vel_command_b = torch.tensor(
        [[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.0], [0.6, 0.0, 0.0]]
      )

  recorded: dict[str, torch.Tensor] = {}

  def _update_env_origins(env_ids, move_up, move_down):
    recorded["move_up"] = move_up.clone()
    recorded["move_down"] = move_down.clone()

  # Env 0: walked 4.5 m (past 4.2 m promotion cap) without falling -> promote.
  # Env 1: walked 3.0 m (between 2.0 m demote cap and 4.2 m promote cap) -> stay (no demotion!).
  # Env 2: walked 1.2 m (< 2.0 m demote cap) -> demote.
  # Env 3: standing (cmd_dist=0.2 < 1.0) -> neither promote nor demote.
  # Env 4: walked 4.5 m BUT terminated by falling -> must NOT promote (blocks stair-slide inflation).
  root_pos = torch.tensor(
    [[4.5, 0.0, 0.8], [3.0, 0.0, 0.8], [1.2, 0.0, 0.8], [0.5, 0.0, 0.8], [4.5, 0.0, 0.8]]
  )
  mock_terrain = SimpleNamespace(
    cfg=SimpleNamespace(
      terrain_generator=SimpleNamespace(
        size=(9.0, 9.0),
        sub_terrains={"stairs_up": None, "stairs_down": None, "gap": None, "platform": None},
      )
    ),
    terrain_levels=torch.tensor([1, 1, 1, 1, 9]),
    terrain_types=torch.tensor([0, 1, 2, 3, 1]),
    terrain_origins=torch.zeros(10, 4, 3),
    update_env_origins=_update_env_origins,
  )
  cmd = _MockCmd()
  mock_env = SimpleNamespace(
    common_step_counter=100,
    max_episode_length_s=20.0,
    step_dt=0.02,
    episode_length_buf=torch.full((5,), 1000),
    termination_manager=SimpleNamespace(
      terminated=torch.tensor([False, False, False, False, True])
    ),
    scene=SimpleNamespace(
      terrain=mock_terrain,
      __getitem__=lambda self, k: SimpleNamespace(data=SimpleNamespace(root_link_pos_w=root_pos)),
    ),
    command_manager=SimpleNamespace(get_term=lambda name: cmd),
  )
  # Allow subscripting env.scene["robot"]
  class _Scene:
    terrain = mock_terrain
    def __getitem__(self, key):
      assert key == "robot"
      return SimpleNamespace(data=SimpleNamespace(root_link_pos_w=root_pos))

  mock_env.scene = _Scene()
  metrics = cref_terrain_levels_vel(mock_env, torch.arange(5))  # type: ignore[arg-type]
  assert torch.equal(recorded["move_up"], torch.tensor([True, False, False, False, False]))
  assert torch.equal(recorded["move_down"], torch.tensor([False, False, True, False, False]))
  assert metrics["max_level_frac"].item() == pytest.approx(0.2)
  assert {"mean", "max", "max_level_frac", "stairs_up", "stairs_down", "gap", "platform"} == set(
    metrics.keys()
  )
