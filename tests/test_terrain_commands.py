"""Tests for the tile-axis terrain velocity command and run-up spawn reset event."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, wrap_to_pi

from cref_mjlab.mdp.commands import (
  CReFTerrainVelocityCommand,
  make_cref_terrain_command_cfg,
  snap_heading_to_tile_axis,
)

_JITTER = math.radians(15.0)


def test_snap_heading_to_tile_axis() -> None:
  heading = torch.tensor([0.1, -0.2, 1.4, 1.8, 3.0, -3.0, -1.7])
  snapped = snap_heading_to_tile_axis(heading)
  expected = torch.tensor([0.0, 0.0, math.pi / 2, math.pi / 2, math.pi, -math.pi, -math.pi / 2])
  assert torch.allclose(torch.abs(wrap_to_pi(snapped - expected)), torch.zeros(7), atol=1e-6)


def _make_mock_env(spawn_yaw: torch.Tensor) -> SimpleNamespace:
  n = spawn_yaw.shape[0]
  zeros = torch.zeros(n)
  quat = quat_from_euler_xyz(zeros, zeros, spawn_yaw)
  qpos = torch.cat([torch.zeros(n, 3), quat], dim=-1)
  robot = SimpleNamespace(
    data=SimpleNamespace(
      heading_w=spawn_yaw.clone(),
      forward_vec_b=torch.tensor([1.0, 0.0, 0.0]).repeat(n, 1),
    ),
    indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7)),
  )
  return SimpleNamespace(
    num_envs=n,
    device="cpu",
    step_dt=0.02,
    scene={"robot": robot},
    sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
    episode_length_buf=torch.zeros(n, dtype=torch.long),
  )


def test_terrain_command_locks_heading_to_spawn_and_tile_axis() -> None:
  cfg = make_cref_terrain_command_cfg()
  assert cfg.ranges.lin_vel_x == (0.4, 1.0)
  assert cfg.ranges.lin_vel_y == (0.0, 0.0)
  assert cfg.heading_jitter_rad == pytest.approx(_JITTER)

  n = 256
  axes = torch.randint(0, 4, (n,)).float() * (math.pi / 2)
  spawn_yaw = wrap_to_pi(axes + torch.empty(n).uniform_(-_JITTER, _JITTER))
  env = _make_mock_env(spawn_yaw)
  term = cfg.build(env)  # type: ignore[arg-type]
  assert isinstance(term, CReFTerrainVelocityCommand)

  # Reset: heading target equals exact spawn yaw (no initial turning arc).
  torch.manual_seed(0)
  term.reset(torch.arange(n))
  assert torch.allclose(wrap_to_pi(term.heading_target - spawn_yaw), torch.zeros(n), atol=1e-5)
  assert torch.allclose(wrap_to_pi(term.episode_axis - axes), torch.zeros(n), atol=1e-5)
  term._resolve_command(spawn_yaw)
  turning = term.is_turn_in_place_env
  assert 5 <= int(turning.sum()) <= 55  # ~10% of 256 envs
  assert torch.all(term.command[turning, 0] == 0.0)
  assert torch.all(term.command[turning, 1] == 0.0)
  assert torch.all(term.command[turning, 2].abs() >= 0.3 - 1e-6)
  assert torch.all(term.command[turning, 2].abs() <= 1.0 + 1e-6)
  assert not bool(term.is_heading_env[turning].any())
  assert not bool(term.is_standing_env[turning].any())

  moving = (~term.is_standing_env) & (~turning)
  assert torch.all(term.command[moving, 0] >= 0.4) and torch.all(term.command[moving, 0] <= 1.0)
  assert torch.allclose(term.command[moving, 2], torch.zeros(int(moving.sum())), atol=1e-5)
  assert torch.all(term.command[:, 1] == 0.0)

  # Mid-episode resample: heading stays within the jitter band around the episode axis,
  # while turn-in-place envs remain vx=0 with |wz| in [0.3, 1.0].
  for _ in range(5):
    term._resample_command(torch.arange(n))
    term._resolve_command(spawn_yaw)
    offset = wrap_to_pi(term.heading_target - axes)
    assert torch.all(offset.abs() <= _JITTER + 1e-5)
    assert torch.all(term.command[turning, 0] == 0.0)
    assert torch.all(term.command[turning, 2].abs() >= 0.3 - 1e-6)


def test_terrain_command_without_heading_is_plain_forward_command() -> None:
  cfg = make_cref_terrain_command_cfg()
  cfg.heading_command = False
  cfg.rel_heading_envs = 0.0
  cfg.ranges.heading = None
  cfg.ranges.lin_vel_x = (0.6, 0.6)
  cfg.ranges.ang_vel_z = (0.0, 0.0)
  env = _make_mock_env(torch.zeros(8))
  term = cfg.build(env)  # type: ignore[arg-type]
  term.reset(torch.arange(8))
  term._resolve_command(torch.zeros(8))
  moving = ~term.is_standing_env
  assert torch.allclose(term.command[moving, 0], torch.full((int(moving.sum()),), 0.6))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJLab sim")
def test_tile_axis_spawn_and_heading_in_terrain_env() -> None:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import cref_mjlab.tasks  # noqa: F401

  cfg = load_env_cfg("CReF-G1-Full", play=False)
  cfg.scene.num_envs = 64
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  robot = env.scene["robot"]
  term = env.command_manager.get_term("twist")
  assert isinstance(term, CReFTerrainVelocityCommand)

  heading = robot.data.heading_w
  axis = snap_heading_to_tile_axis(heading)
  assert torch.all(wrap_to_pi(heading - axis).abs() <= _JITTER + 1e-3)
  assert torch.allclose(wrap_to_pi(term.heading_target - heading), torch.zeros_like(heading), atol=1e-3)

  # Spawn sits 0.6 m behind the tile origin along the heading (+-0.25 m lateral).
  rel = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  fwd = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
  left = torch.stack([-torch.sin(heading), torch.cos(heading)], dim=-1)
  along = (rel * fwd).sum(dim=-1)
  lateral = (rel * left).sum(dim=-1)
  assert torch.allclose(along, torch.full_like(along, -0.6), atol=0.02)
  assert torch.all(lateral.abs() <= 0.25 + 0.02)

  actions = torch.zeros(64, 15, device="cuda:0")
  for _ in range(5):
    _, rewards, _, _, _ = env.step(actions)
    assert torch.isfinite(rewards).all()
  assert torch.isfinite(env.reward_manager._episode_sums["feet_swing_clearance"]).all()
  env.close()


def test_flat_curved_to_straight_resample_anchors_current_heading() -> None:
  """Flat mid-episode resample anchors heading_target to current heading, avoiding 75-deg termination."""
  from mjlab.tasks.registry import load_env_cfg

  import cref_mjlab.tasks  # noqa: F401
  from cref_mjlab.mdp.terminations import heading_deviation_exceeded

  # Verify play=True keeps num_cols aligned with all 5 sub-terrains (including 'flat').
  play_cfg = load_env_cfg("CReF-G1-Full", play=True)
  tg = play_cfg.scene.terrain.terrain_generator
  assert tg is not None
  assert tg.num_cols == len(tg.sub_terrains) == 5

  cfg = make_cref_terrain_command_cfg()
  cfg.rel_standing_envs = 0.0
  cfg.rel_turn_in_place_envs = 0.0
  cfg.rel_flat_curved_envs = 0.0  # force straight resample after curved turn

  # Env 0: obstacle column (col 0); Env 1: flat column (col 4).
  spawn_yaw = torch.tensor([0.0, 0.0])
  env = _make_mock_env(spawn_yaw)
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(
      terrain_generator=SimpleNamespace(
        sub_terrains={
          "stairs_up": None,
          "stairs_down": None,
          "gap": None,
          "platform": None,
          "flat": None,
        }
      )
    ),
    terrain_types=torch.tensor([0, 4]),
  )
  class _MockScene(dict):
    def __init__(self, items: dict, terr: SimpleNamespace) -> None:
      super().__init__(items)
      self.terrain = terr

  env.scene = _MockScene({"robot": env.scene["robot"]}, terrain)
  term = cfg.build(env)  # type: ignore[arg-type]
  term.reset(torch.arange(2))

  # Simulate flat env 1 turning 160 deg during a curved segment, while obstacle env 0 drifts 30 deg.
  turned_heading = torch.tensor([math.radians(30.0), math.radians(160.0)])
  env.scene["robot"].data.heading_w = turned_heading
  term._resample_command(torch.arange(2))

  # Obstacle env 0 stays anchored to episode_axis (0 deg +- 15 deg).
  assert abs(wrap_to_pi(term.heading_target[0] - 0.0).item()) <= _JITTER + 1e-5
  # Flat env 1 anchors to its current heading (160 deg +- 15 deg), so heading_deviation is False.
  assert abs(wrap_to_pi(term.heading_target[1] - math.radians(160.0)).item()) <= _JITTER + 1e-5

  env.command_manager = SimpleNamespace(get_term=lambda name: term)
  term._resolve_command(turned_heading)
  dev = heading_deviation_exceeded(env, command_name="twist")  # type: ignore[arg-type]
  assert not bool(dev[1].item())
