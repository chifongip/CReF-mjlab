"""Unit and integration checks for all 21 CReF Table I reward terms."""

from __future__ import annotations

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import cref_mjlab.tasks  # noqa: F401
from cref_mjlab.mdp.rewards import (
  FeetAirTimeReward,
  FeetContactReward,
  FeetSwingClearanceReward,
  FootImpactAccReward,
  FootImpactVelReward,
  fcqr_foothold_penalty,
  foot_slip_penalty,
  foot_vertical_contact_mask,
  stumble_penalty,
  torso_ang_vel_xy_l2,
  torso_orientation_exp,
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
      self.data = SimpleNamespace(
        body_link_lin_vel_w=vel_w,
        body_link_pos_w=torch.tensor(
          [
            [[0.0, 0.12, 0.08], [0.0, -0.12, 0.03]],  # foot 0 5cm above foot 1
            [[0.0, 0.12, 0.20], [0.0, -0.12, 0.03]],  # foot 0 17cm above foot 1
          ]
        ),
        body_link_quat_w=torch.tensor(
          [
            [[1.0, 0.0, 0.0, 0.0]],  # upright torso
            [[0.9238795, 0.3826834, 0.0, 0.0]],  # 45 deg roll tilt
          ]
        ),
        body_link_ang_vel_w=torch.tensor(
          [
            [[0.0, 0.0, 2.0]],  # pure yaw -> 0 xy penalty
            [[1.0, 0.0, 0.0]],  # 1 rad/s roll -> 1.0 xy penalty
          ]
        ),
        joint_pos=torch.tensor([[0.0], [0.5]]),
      )

    def find_bodies(self, names, preserve_order=True):
      del preserve_order
      if tuple(names) == ("torso_link",):
        return [0], ("torso_link",)
      return [0, 1], ("left_ankle_roll_link", "right_ankle_roll_link")

    def find_joints(self, names, preserve_order=True):
      del names, preserve_order
      return [0], ("waist_yaw_joint",)

  vel_w = torch.tensor(
    [
      [[0.0, 0.0, -2.0], [0.0, 0.0, -3.0]],  # foot 0 in contact at 3D speed 2.0
      [[0.3, 0.4, -1.2], [1.0, 0.0, 0.0]],  # foot 0 in contact at 3D speed 1.3
    ]
  )
  local_offsets = torch.tensor([[0.0, 0.0, 1.2], [0.5, 0.0, 1.2]])
  hit_pos_w = torch.tensor(
    [
      [[0.0, 0.0, 0.0], [0.5, 0.0, 0.25], [0.0, 0.0, 0.0], [0.5, 0.0, 0.25]],
      [[0.0, 0.0, 0.25], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
    ]
  )
  cmd_buf = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
  mock_env = SimpleNamespace(
    num_envs=2,
    step_dt=0.02,
    device="cpu",
    command_manager=SimpleNamespace(get_command=lambda name: cmd_buf),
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

  # Table I foot slip uses 3D foot speed ||v_xyz^f|| during ||F^f|| > 5 N contact.
  slip = foot_slip_penalty(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(slip, torch.tensor([2.0, 1.3]), atol=1e-6)

  # Torso uprightness + waist yaw alignment and torso roll/pitch angular velocity.
  torso_ori = torso_orientation_exp(mock_env, sigma=0.05)  # type: ignore[arg-type]
  assert torso_ori[0] == pytest.approx(1.0, abs=1e-5)
  assert torso_ori[1] < 0.01  # 45 deg roll + 0.5 rad waist yaw strongly penalized
  torso_ang = torso_ang_vel_xy_l2(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(torso_ang, torch.tensor([0.0, 1.0]), atol=1e-5)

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

  # Pre-impact FootImpactVelReward: step 0 in air at vz=-1.5, step 1 lands with post-impact vz=0.
  iv_cfg = SimpleNamespace(params={"sensor_name": "feet_ground_contact", "v_0": 0.5, "force_threshold": 1.0})
  iv_term = FootImpactVelReward(iv_cfg, mock_env)  # type: ignore[arg-type]
  mock_env.scene["feet_ground_contact"].data.force = torch.zeros(2, 2, 3)
  mock_env.scene["robot"].data.body_link_lin_vel_w = torch.tensor(
    [[[0.0, 0.0, -1.5], [0.0, 0.0, -0.2]], [[0.0, 0.0, -0.3], [0.0, 0.0, -2.0]]]
  )
  assert torch.allclose(iv_term(mock_env), torch.zeros(2))  # in air -> 0
  # Touchdown on both feet with post-impact vz=0: pre-impact excess is [1.0, 1.5].
  mock_env.scene["feet_ground_contact"].data.force = torch.tensor(
    [[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]], [[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]]
  )
  mock_env.scene["robot"].data.body_link_lin_vel_w = torch.zeros(2, 2, 3)
  assert torch.allclose(iv_term(mock_env), torch.tensor([1.0, 1.5]), atol=1e-6)
  # Sustained contact at vz=0 -> 0.
  assert torch.allclose(iv_term(mock_env), torch.zeros(2))

  # Contact-filtered FeetAirTimeReward ignores sub-1 N chatter, 1-step drops, and standing cmds.
  at_cfg = SimpleNamespace(
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "u_s": 0.1,
      "threshold_s": 0.5,
      "force_threshold": 1.0,
    }
  )
  at_term = FeetAirTimeReward(at_cfg, mock_env)  # type: ignore[arg-type]
  planted = torch.tensor(
    [[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]], [[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]]
  )
  foot0_air = torch.tensor(
    [[[0.0, 0.0, -0.3], [0.0, 0.0, -200.0]], [[0.0, 0.0, -0.3], [0.0, 0.0, -200.0]]]
  )
  # Step 0: both planted.
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.zeros(2))
  # 1-step contact drop followed immediately by planted -> ignored by 2-step contact_filt.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(at_term(mock_env), torch.zeros(2))
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.zeros(2))
  # 5 consecutive steps with foot 0 in air (0.3 N chatter < 1 N) -> 0.10 s compensated air time.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  for _ in range(5):
    assert torch.allclose(at_term(mock_env), torch.zeros(2))
  # Touchdown: env 0 (moving, vx=0.5) gets (0.5 - 0.10) = 0.40; env 1 (standing) gated to 0.0.
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.tensor([0.40, 0.0]), atol=1e-6)
  # Healthy 0.54 s swing (27 steps in air) lies inside [0.5, 0.6] deadband -> 0.0 (no bonus).
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  for _ in range(27):
    assert torch.allclose(at_term(mock_env), torch.zeros(2))
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.zeros(2), atol=1e-6)
  # Prolonged 1.0 s flamingo hesitation (50 steps in air) -> overshoot 0.5 * (1.0 - 0.6) = 0.20.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  for _ in range(50):
    assert torch.allclose(at_term(mock_env), torch.zeros(2))
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.tensor([0.20, 0.0]), atol=1e-5)

  # FeetContactReward uses matching 2-step OR contact_filt so 1-step unloads cannot farm reward.
  fc_cfg = SimpleNamespace(
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "u_s": 0.1,
      "window_s": 0.2,
      "force_threshold": 1.0,
    }
  )
  fc_term = FeetContactReward(fc_cfg, mock_env)  # type: ignore[arg-type]
  mock_env.scene["feet_ground_contact"].data.force = planted
  # Env 0 moving (both feet planted -> 0.0), Env 1 standing (-> 1.0).
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 1.0]))
  # 1-step foot 0 unload followed by planted -> contact_filt stays double-stance -> env 0 stays 0.0.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 1.0]))
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 1.0]))
  # 2 consecutive unloaded steps confirm single-foot contact -> env 0 receives 1.0.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 1.0]))
  assert torch.allclose(fc_term(mock_env), torch.tensor([1.0, 1.0]))

  # FeetSwingClearanceReward: single-support dense clearance gated to moving cmds, 2-step filter,
  # and max_air_time_s cap to prevent flamingo hovering.
  sc_cfg = SimpleNamespace(
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "u_s": 0.1,
      "target_height_m": 0.10,
      "max_air_time_s": 0.5,
      "force_threshold": 1.0,
    }
  )
  sc_term = FeetSwingClearanceReward(sc_cfg, mock_env)  # type: ignore[arg-type]
  # Double support -> 0.0 for both envs.
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(sc_term(mock_env), torch.zeros(2))
  # 1-step unload chatter -> contact_filt stays double-support -> 0.0.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(sc_term(mock_env), torch.zeros(2))
  # 2nd unloaded step confirms single-support: env 0 (moving, dz=0.05/0.10) -> 0.5; env 1 (standing) -> 0.0.
  assert torch.allclose(sc_term(mock_env), torch.tensor([0.5, 0.0]), atol=1e-6)
  # Clamping at target_height_m=0.10 when env 1 moves too (dz=0.17 -> 1.0).
  cmd_buf[1, 2] = 0.5  # turning in place counts as moving
  assert torch.allclose(sc_term(mock_env), torch.tensor([0.5, 1.0]), atol=1e-6)
  # Holding foot in air past max_air_time_s=0.50 s (25 filtered steps total -> 26th step = 0.52 s) drops to 0.0.
  for _ in range(23):
    assert torch.allclose(sc_term(mock_env), torch.tensor([0.5, 1.0]), atol=1e-6)
  assert torch.allclose(sc_term(mock_env), torch.zeros(2))
  # Reset contact restores clearance on the next valid swing.
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(sc_term(mock_env), torch.zeros(2))
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(sc_term(mock_env), torch.zeros(2))
  # Descending swing (z_swing < z_stance) clamps cleanly at 0.0 (no negative penalty).
  mock_env.scene["robot"].data.body_link_pos_w = torch.tensor(
    [
      [[0.0, 0.12, 0.01], [0.0, -0.12, 0.10]],
      [[0.0, 0.12, 0.20], [0.0, -0.12, 0.03]],
    ]
  )
  assert torch.allclose(sc_term(mock_env), torch.tensor([0.0, 1.0]), atol=1e-6)
  # Two-foot flight (both unloaded for 2 steps) -> single_contact is False -> 0.0 (no jumping exploit).
  mock_env.scene["feet_ground_contact"].data.force = torch.zeros(2, 2, 3)
  sc_term(mock_env)  # 1st step still sees foot 1 via prev_raw
  assert torch.allclose(sc_term(mock_env), torch.zeros(2))
  cmd_buf[1, 2] = 0.0

  # Restore vel_w & force for FootImpactAccReward check.
  mock_env.scene["robot"].data.body_link_lin_vel_w = vel_w
  mock_env.scene["feet_ground_contact"].data.force = force
  acc_cfg = SimpleNamespace(params={"sensor_name": "feet_ground_contact", "a_0": 25.0})
  acc_term = FootImpactAccReward(acc_cfg, mock_env)  # type: ignore[arg-type]
  acc_first = acc_term(mock_env)  # first step skips diff
  assert torch.allclose(acc_first, torch.zeros(2))
  # Next step changes v_z from [-2.0, -1.2] to 0.0 -> |a_z| = [100, 60] > 25 -> excess = [75, 35].
  mock_env.scene["robot"].data.body_link_lin_vel_w = torch.zeros(2, 2, 3)
  acc_second = acc_term(mock_env)
  assert torch.allclose(acc_second, torch.tensor([75.0, 35.0]), atol=1e-5)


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
    "torso_orientation",
    "feet_contact",
    "feet_swing_clearance",
    "feet_y_distance",
    "foothold_placement",
    "base_height",
    "lin_vel_z",
    "ang_vel_xy",
    "torso_ang_vel_xy",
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
  assert cfg.rewards["ang_vel_tracking"].weight == pytest.approx(2.5)
  assert cfg.rewards["feet_air_time"].weight == pytest.approx(-8.0)
  assert cfg.rewards["feet_air_time"].params["max_air_time_s"] == pytest.approx(0.6)
  assert cfg.rewards["feet_air_time"].params["overshoot_weight"] == pytest.approx(0.5)
  assert cfg.rewards["foothold_placement"].weight == pytest.approx(3.0)
  assert cfg.rewards["foothold_placement"].params["s_xz"] == pytest.approx(0.05)
  assert cfg.rewards["feet_swing_clearance"].weight == pytest.approx(0.5)
  assert cfg.rewards["feet_swing_clearance"].params["max_air_time_s"] == pytest.approx(0.5)
  assert cfg.rewards["hip_pos"].weight == pytest.approx(-1.5)
  assert cfg.rewards["ankle_pos"].weight == pytest.approx(-2.0)
  assert cfg.rewards["joint_vel"].weight == pytest.approx(-3e-4)

  from cref_mjlab.rl.config import make_cref_rl_cfg

  assert make_cref_rl_cfg().algorithm.entropy_coef == pytest.approx(0.002)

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
