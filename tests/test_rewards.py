"""Unit and integration checks for all 21 CReF Table I reward terms."""

from __future__ import annotations

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import cref_mjlab.tasks  # noqa: F401
from cref_mjlab.mdp.rewards import (
  FootImpactAccReward,
  fcqr_foothold_penalty,
  foot_impact_vel_penalty,
  foot_slip_penalty,
  foot_vertical_contact_mask,
  stumble_penalty,
)


def test_negative_netforce_contact_and_reward_edge_cases() -> None:
  from types import SimpleNamespace

  force = torch.tensor(
    [
      [[0.0, 0.0, -400.0], [0.0, 0.0, -0.5]],
      [[100.0, 0.0, -10.0], [0.2, 0.0, -0.01]],
    ]
  )
  mask = foot_vertical_contact_mask(force, threshold=5.0)
  assert torch.equal(mask, torch.tensor([[True, False], [True, False]]))

  class _MockAsset:
    def __init__(self, vel_w: torch.Tensor) -> None:
      self.data = SimpleNamespace(body_link_lin_vel_w=vel_w)

    def find_bodies(self, names, preserve_order=True):
      del names, preserve_order
      return [0, 1], ("left_ankle_roll_link", "right_ankle_roll_link")

  vel_w = torch.tensor(
    [
      [[0.0, 0.0, -2.0], [0.0, 0.0, -3.0]],  # pure vertical velocity -> 0 slip
      [[0.3, 0.4, -1.5], [1.0, 0.0, 0.0]],  # foot 0 in contact at speed 0.5 -> 0.5 slip
    ]
  )
  local_offsets = torch.tensor([[0.0, 0.0, 1.2], [0.5, 0.0, 1.2]])
  hit_pos_w = torch.tensor(
    [
      [[0.0, 0.0, 0.0], [0.5, 0.0, 0.25], [0.0, 0.0, 0.0], [0.5, 0.0, 0.25]],
      [[0.0, 0.0, 0.25], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
    ]
  )
  mock_env = SimpleNamespace(
    num_envs=2,
    step_dt=0.02,
    device="cpu",
    scene={
      "robot": _MockAsset(vel_w),
      "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(force=force)),
      "foot_pointcloud": SimpleNamespace(
        num_rays_per_frame=2,
        _local_offsets=local_offsets,
        data=SimpleNamespace(
          hit_pos_w=hit_pos_w,
          distances=torch.ones(2, 4),
          frame_pos_w=torch.zeros(2, 2, 3),
        ),
      ),
    },
  )

  slip = foot_slip_penalty(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(slip, torch.tensor([0.0, 0.5]), atol=1e-6)

  # Noise case on second foot of env 1 must NOT trigger stumble when alone.
  noise_force = torch.tensor([[[0.2, 0.0, -0.01], [0.0, 0.0, -300.0]], [[100.0, 0.0, -10.0], [0.0, 0.0, 0.0]]])
  mock_env.scene["feet_ground_contact"].data.force = noise_force
  stumb = stumble_penalty(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(stumb, torch.tensor([0.0, 1.0]))

  mock_env.scene["feet_ground_contact"].data.force = force
  fcqr = fcqr_foothold_penalty(mock_env)  # type: ignore[arg-type]
  # Env 0: ray 0 (within foot_radius=0.12) matches z=0 -> penalty 0 despite ray 1 at x=0.5!
  # Env 1: foot 0 in contact has ray 0 at z=0.25 -> penalty 1.
  assert torch.allclose(fcqr, torch.tensor([0.0, 1.0]))

  impact_v = foot_impact_vel_penalty(mock_env, v_0=0.5)  # type: ignore[arg-type]
  assert torch.allclose(impact_v, torch.tensor([1.5, 1.0]))

  acc_cfg = SimpleNamespace(params={"sensor_name": "feet_ground_contact", "a_0": 25.0})
  acc_term = FootImpactAccReward(acc_cfg, mock_env)  # type: ignore[arg-type]
  acc_first = acc_term(mock_env)  # first step skips diff
  assert torch.allclose(acc_first, torch.zeros(2))
  # Next step changes v_z from -2.0 to 0.0 -> |a_z| = 100 > 25 -> excess = 75 on foot 0.
  mock_env.scene["robot"].data.body_link_lin_vel_w = torch.zeros(2, 2, 3)
  acc_second = acc_term(mock_env)
  assert torch.allclose(acc_second, torch.tensor([75.0, 50.0]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJLab sim")
def test_all_table1_rewards_active_and_finite() -> None:
  cfg = load_env_cfg("CReF-G1-Full", play=False)
  cfg.scene.num_envs = 8
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum = {}

  expected_terms = {
    "lin_vel_tracking",
    "ang_vel_tracking",
    "orientation",
    "feet_contact",
    "feet_y_distance",
    "foothold_placement",
    "base_height",
    "lin_vel_z",
    "ang_vel_xy",
    "joint_vel",
    "action_rate",
    "action_smoothness",
    "feet_air_time",
    "foot_slip",
    "foot_impact_acc",
    "foot_impact_vel",
    "dof_pos_limits",
    "dof_vel_limits",
    "hip_pos",
    "ankle_pos",
    "stumble",
  }
  assert set(cfg.rewards.keys()) == expected_terms

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  actions = torch.zeros(8, 15, device="cuda:0")
  for _ in range(5):
    _, rewards, _, _, _ = env.step(actions)
    assert torch.isfinite(rewards).all()

  # Check per-term episode sums exist and are finite.
  for name in expected_terms:
    term_buf = env.reward_manager._episode_sums[name]
    assert torch.isfinite(term_buf).all(), f"Reward '{name}' produced non-finite values"

  # Check zero-contact safety in base_height: lift robot above ground in qpos & step.
  robot = env.scene["robot"]
  pose = robot.data.root_link_pose_w.clone()
  pose[:, 2] = 2.5  # high in the air -> zero foot contact force
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  env.sim.sense()
  bh_fn = env.reward_manager.get_term_cfg("base_height").func
  bh_val = bh_fn(env, **env.reward_manager.get_term_cfg("base_height").params)
  assert torch.isfinite(bh_val).all()
  env.close()
