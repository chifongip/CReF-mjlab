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
  FlatExcessSwingHeightPenalty,
  FootImpactAccReward,
  FootImpactVelReward,
  VariablePosturePenalty,
  base_height_exp,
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
            [[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]],  # torso/foot0 yaw=2 rad/s, foot1=0
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # torso/foot0 roll=1 rad/s, yaw=0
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

  # Foot slip penalizes linear ||v_xyz|| + 0.20 * |omega_z| during ||F^f|| > 5 N contact.
  # Env 0 foot 0: linear 2.0 + 0.20 * 2.0 = 2.4; Env 1 foot 0: linear 1.3 + 0.0 = 1.3.
  slip = foot_slip_penalty(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(slip, torch.tensor([2.4, 1.3]), atol=1e-6)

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
  # Touchdown on both feet with post-impact vz=0: pre-impact excess is [1.0, 1.5],
  # dt-compensated (/ 0.02 = * 50) -> [50.0, 75.0].
  mock_env.scene["feet_ground_contact"].data.force = torch.tensor(
    [[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]], [[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]]
  )
  mock_env.scene["robot"].data.body_link_lin_vel_w = torch.zeros(2, 2, 3)
  assert torch.allclose(iv_term(mock_env), torch.tensor([1.0, 1.5]) / 0.02, atol=1e-4)
  # Sustained contact at vz=0 -> 0.
  assert torch.allclose(iv_term(mock_env), torch.zeros(2))

  # Contact-filtered, dt-compensated FeetAirTimeReward ignores sub-1 N chatter, 1-step drops, and standing cmds.
  at_cfg = SimpleNamespace(
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "u_s": 0.1,
      "threshold_s": 0.4,
      "max_air_time_s": 0.9,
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
  # Touchdown: env 0 (moving, vx=0.5) gets (0.4 - 0.10) / 0.02 = 15.0; env 1 (standing) gated to 0.0.
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.tensor([0.30 / 0.02, 0.0]), atol=1e-4)
  # Healthy 0.54 s swing (27 steps in air) lies inside [0.4, 0.9] deadband -> 0.0 (no bonus).
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  for _ in range(27):
    assert torch.allclose(at_term(mock_env), torch.zeros(2))
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.zeros(2), atol=1e-5)
  # Prolonged 1.1 s flamingo hesitation (55 steps in air) -> overshoot 0.5 * (1.1 - 0.9) / 0.02 = 5.0.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  for _ in range(55):
    assert torch.allclose(at_term(mock_env), torch.zeros(2))
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(at_term(mock_env), torch.tensor([0.10 / 0.02, 0.0]), atol=1e-4)

  # FeetContactReward uses matching 2-step OR contact_filt for moving single-support
  # and requires raw both-feet contact during standing commands (blocks 0-vel micro-stepping).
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
  # Env 0 moving (both feet planted -> 0.0), Env 1 standing with both feet planted (-> 1.0).
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 1.0]))
  # 1-step foot 0 unload: env 0 contact_filt stays double-stance (0.0); env 1 loses standing credit (0.0).
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 0.0]))
  # Back to both planted: env 0 stays 0.0; env 1 regains standing credit (1.0).
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 1.0]))
  # 2 consecutive unloaded steps confirm single-foot contact -> env 0 receives 1.0, env 1 stays 0.0.
  mock_env.scene["feet_ground_contact"].data.force = foot0_air
  assert torch.allclose(fc_term(mock_env), torch.tensor([0.0, 0.0]))
  assert torch.allclose(fc_term(mock_env), torch.tensor([1.0, 0.0]))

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


def test_feet_swing_clearance_terrain_relative_with_progress_guard() -> None:
  from types import SimpleNamespace

  # 4 rays per foot at foot-frame x = [-0.08, 0.0, 0.16, 0.50]; window [-0.08, 0.20] keeps 0..2.
  local_offsets = torch.tensor(
    [[-0.08, 0.0, 1.5], [0.0, 0.0, 1.5], [0.16, 0.0, 1.5], [0.50, 0.0, 1.5]]
  )
  hit_pos_w = torch.zeros(2, 8, 3)
  # Env 1, foot 0: riser (0.20 m) at x = 0.16 inside window, 0.40 m tread at x = 0.50 outside it.
  hit_pos_w[1, 2, 2] = 0.20
  hit_pos_w[1, 3, 2] = 0.40
  distances = torch.ones(2, 8)
  ray_data = SimpleNamespace(hit_pos_w=hit_pos_w, distances=distances)

  class _Robot:
    def __init__(self) -> None:
      self.data = SimpleNamespace(
        site_pos_w=torch.tensor(
          [[[0.0, 0.12, 0.05], [0.0, -0.12, 0.0]], [[0.0, 0.12, 0.15], [0.0, -0.12, 0.0]]]
        ),
        body_link_lin_vel_w=torch.tensor(
          [[[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
      )

    def find_bodies(self, names, preserve_order=True):
      del names, preserve_order
      return [0, 1], ("left_ankle_roll_link", "right_ankle_roll_link")

    def find_sites(self, names, preserve_order=True):
      del names, preserve_order
      return [0, 1], ("left_foot_center", "right_foot_center")

  planted = torch.tensor(
    [[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]], [[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]]
  )
  foot0_air = torch.tensor(
    [[[0.0, 0.0, -0.3], [0.0, 0.0, -200.0]], [[0.0, 0.0, -0.3], [0.0, 0.0, -200.0]]]
  )
  contact = SimpleNamespace(data=SimpleNamespace(force=planted))
  cmd_buf = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
  robot = _Robot()
  mock_env = SimpleNamespace(
    num_envs=2,
    step_dt=0.02,
    device="cpu",
    command_manager=SimpleNamespace(get_command=lambda name: cmd_buf),
    scene={
      "robot": robot,
      "feet_ground_contact": contact,
      "foot_pointcloud": SimpleNamespace(
        num_rays_per_frame=4, _local_offsets=local_offsets, data=ray_data
      ),
    },
  )
  cfg = SimpleNamespace(
    params={
      "sensor_name": "feet_ground_contact",
      "ray_sensor_name": "foot_pointcloud",
      "command_name": "twist",
      "u_s": 0.1,
      "target_height_m": 0.10,
      "window_x_min": -0.08,
      "window_x_max": 0.20,
      "min_progress_speed": 0.2,
      "force_threshold": 1.0,
    }
  )
  term = FeetSwingClearanceReward(cfg, mock_env)  # type: ignore[arg-type]
  assert term.window_mask.tolist() == [True, True, True, False]

  # Double support -> 0; first unloaded step is masked by the 2-step contact filter.
  assert torch.allclose(term(mock_env), torch.zeros(2))
  contact.data.force = foot0_air
  assert torch.allclose(term(mock_env), torch.zeros(2))
  # Env 0 flat: 5 cm / 10 cm -> 0.5. Env 1: sole 0.15 m is below the 0.20 m riser -> 0.0
  # (the old stance-foot-relative form would have paid 1.0 here).
  assert torch.allclose(term(mock_env), torch.tensor([0.5, 0.0]), atol=1e-6)
  # Env 1 lifts 5 cm above the riser lip -> 0.5; the 0.40 m tread outside the window is ignored.
  robot.data.site_pos_w[1, 0, 2] = 0.25
  assert torch.allclose(term(mock_env), torch.tensor([0.5, 0.5]), atol=1e-6)
  # Gap pit: all env 0 foot 0 rays miss -> floored at stance sole height (0.0 m) so
  # sole_z = 0.05 m earns 0.5 (not free 1.0) and drooping into the pit (-0.05 m) earns 0.0.
  distances[0, :4] = -1.0
  assert torch.allclose(term(mock_env), torch.tensor([0.5, 0.5]), atol=1e-6)
  robot.data.site_pos_w[0, 0, 2] = -0.05
  assert torch.allclose(term(mock_env), torch.tensor([0.0, 0.5]), atol=1e-6)
  robot.data.site_pos_w[0, 0, 2] = 0.05
  distances[0, :4] = 1.0
  # Hovering swing foot (no forward / upward progress) earns nothing.
  robot.data.body_link_lin_vel_w = torch.zeros(2, 2, 3)
  assert torch.allclose(term(mock_env), torch.zeros(2))
  # Pure upward lift (e.g. in front of a riser) counts as progress.
  robot.data.body_link_lin_vel_w[:, 0, 2] = 0.3
  assert torch.allclose(term(mock_env), torch.tensor([0.5, 0.5]), atol=1e-6)
  # Backward foot motion along a yawed (+90 deg) heading is not progress: v_fwd = -0.5 along +Y.
  robot.data.body_link_lin_vel_w = torch.tensor(
    [[[0.0, -0.5, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0]]]
  )
  robot.data.root_link_quat_w = torch.tensor(
    [[0.7071068, 0.0, 0.0, 0.7071068], [0.7071068, 0.0, 0.0, 0.7071068]]
  )
  assert torch.allclose(term(mock_env), torch.tensor([0.0, 0.5]), atol=1e-6)
  # Standing command -> 0.
  cmd_buf.zero_()
  assert torch.allclose(term(mock_env), torch.zeros(2))
  cmd_buf[:, 0] = 0.5
  # Two-foot flight -> not single support -> 0 (after the filter drops the stance foot).
  contact.data.force = torch.zeros(2, 2, 3)
  term(mock_env)
  assert torch.allclose(term(mock_env), torch.zeros(2))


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
    "flat_swing_height",
    "feet_y_distance",
    "foothold_placement",
    "foot_edge_contact",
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
    "pose",
    "same_step",
    "flat_gait_symmetry",
    "stumble",
  }
  assert set(cfg.rewards.keys()) == expected_terms
  assert cfg.rewards["ang_vel_tracking"].weight == pytest.approx(2.5)
  assert cfg.rewards["base_height"].params["sigma"] == pytest.approx(0.02)
  assert cfg.rewards["base_height"].params["flat_target_height"] == pytest.approx(0.72)
  assert cfg.rewards["feet_contact"].params["max_stance_s"] == pytest.approx(1.2)
  assert cfg.rewards["feet_air_time"].weight == pytest.approx(-0.75)
  assert cfg.rewards["feet_air_time"].params["threshold_s"] == pytest.approx(0.4)
  assert cfg.rewards["feet_air_time"].params["max_air_time_s"] == pytest.approx(0.9)
  assert cfg.rewards["feet_air_time"].params["overshoot_weight"] == pytest.approx(0.5)
  assert cfg.rewards["feet_air_time"].params["flat_threshold_s"] == pytest.approx(0.28)
  assert cfg.rewards["feet_air_time"].params["flat_max_air_time_s"] == pytest.approx(0.42)
  assert cfg.rewards["feet_air_time"].params["flat_overshoot_weight"] == pytest.approx(1.0)
  assert cfg.rewards["feet_air_time"].params["flat_scale"] == pytest.approx(1.4)
  assert cfg.rewards["feet_swing_clearance"].params["flat_decay_end_m"] == pytest.approx(0.14)
  assert cfg.rewards["flat_swing_height"].weight == pytest.approx(-5.0)
  assert cfg.rewards["flat_swing_height"].params["max_height_m"] == pytest.approx(0.11)
  assert cfg.rewards["pose"].weight == pytest.approx(-2.0)
  assert cfg.rewards["pose"].params["std_flat"][r".*_hip_pitch_joint"] == pytest.approx(0.50)
  assert cfg.rewards["pose"].params["std_flat"][r".*_knee_joint"] == pytest.approx(0.50)
  assert cfg.rewards["pose"].params["std_flat"][r".*_hip_yaw_joint"] == pytest.approx(0.15)
  assert cfg.rewards["pose"].params["std_flat"][r".*_ankle_pitch_joint"] == pytest.approx(0.25)
  assert cfg.rewards["pose"].params["std_rough"][r".*_hip_yaw_joint"] == pytest.approx(0.22)
  assert cfg.rewards["pose"].params["target_pos_standing"]["left_knee_joint"] == pytest.approx(0.30)
  assert cfg.rewards["pose"].params["target_pos_flat"]["left_knee_joint"] == pytest.approx(0.6851)
  assert cfg.rewards["pose"].params["target_pos_rough"]["left_knee_joint"] == pytest.approx(0.8529)
  assert cfg.rewards["foothold_placement"].weight == pytest.approx(0.25)
  assert cfg.rewards["foothold_placement"].params["s_xz"] == pytest.approx(0.04)
  assert cfg.rewards["foothold_placement"].params["min_air_time_s"] == pytest.approx(0.20)
  assert cfg.rewards["foothold_placement"].params["forward_margin_max"] == pytest.approx(0.15)
  assert cfg.rewards["foothold_placement"].params["climb_bonus_scale"] == pytest.approx(3.0)
  assert cfg.rewards["foothold_placement"].params["climb_elev_thresh_m"] == pytest.approx(0.035)
  assert cfg.rewards["foothold_placement"].params["confirm_force_n"] == pytest.approx(100.0)
  assert cfg.rewards["foothold_placement"].params["vertical_force_ratio"] == pytest.approx(1.5)
  assert cfg.rewards["foot_edge_contact"].weight == pytest.approx(-3.0)
  assert cfg.rewards["orientation"].params["sigma"] == pytest.approx(0.05)
  assert cfg.rewards["feet_y_distance"].weight == pytest.approx(0.5)
  assert cfg.rewards["same_step"].weight == pytest.approx(-0.50)
  assert cfg.rewards["same_step"].params["min_overtake_m"] == pytest.approx(0.12)
  assert cfg.rewards["same_step"].params["stair_min_overtake_m"] == pytest.approx(0.20)
  assert cfg.rewards["same_step"].params["stair_elev_thresh_m"] == pytest.approx(0.035)
  assert cfg.rewards["same_step"].params["confirm_force_n"] == pytest.approx(100.0)
  assert cfg.rewards["same_step"].params["vertical_force_ratio"] == pytest.approx(1.5)
  assert cfg.terminations["climb_same_step"].params["confirm_force_n"] == pytest.approx(100.0)
  assert cfg.terminations["climb_same_step"].params["vertical_force_ratio"] == pytest.approx(1.5)
  assert cfg.rewards["flat_gait_symmetry"].weight == pytest.approx(-0.50)
  assert cfg.rewards["flat_gait_symmetry"].params["knee_deadband_rad"] == pytest.approx(0.05)
  assert cfg.rewards["flat_gait_symmetry"].params["hip_deadband_rad"] == pytest.approx(0.05)
  assert cfg.rewards["flat_gait_symmetry"].params["ankle_deadband_rad"] == pytest.approx(0.05)
  assert cfg.rewards["flat_gait_symmetry"].params["air_deadband_s"] == pytest.approx(0.03)
  assert cfg.rewards["foot_slip"].params["yaw_weight"] == pytest.approx(0.20)
  assert cfg.rewards["lin_vel_tracking"].params["use_heading_gate"] is True
  assert load_env_cfg("CReF-G1-Flat").rewards["lin_vel_tracking"].params["use_heading_gate"] is False
  assert "heading_deviation" in cfg.terminations
  assert "stalled" in cfg.terminations
  assert "climb_same_step" in cfg.terminations
  assert "heading_deviation" not in load_env_cfg("CReF-G1-Full", play=True).terminations
  assert "stalled" not in load_env_cfg("CReF-G1-Full", play=True).terminations
  assert "climb_same_step" not in load_env_cfg("CReF-G1-Full", play=True).terminations
  assert "climb_same_step" not in load_env_cfg("CReF-G1-Flat").terminations
  assert "priv_terrain_scan" in cfg.observations
  assert cfg.rewards["foot_slip"].weight == pytest.approx(-1.0)
  assert cfg.rewards["lin_vel_z"].weight == pytest.approx(-0.4)
  assert cfg.rewards["lin_vel_z"].params["flat_scale"] == pytest.approx(2.5)
  assert cfg.rewards["feet_swing_clearance"].weight == pytest.approx(0.2)
  assert cfg.rewards["feet_swing_clearance"].params["target_height_m"] == pytest.approx(0.08)
  assert cfg.rewards["feet_swing_clearance"].params["flat_target_height_m"] == pytest.approx(0.05)
  assert cfg.rewards["feet_swing_clearance"].params["window_x_max"] == pytest.approx(0.35)
  assert "max_air_time_s" not in cfg.rewards["feet_swing_clearance"].params
  assert cfg.rewards["feet_swing_clearance"].params["min_progress_speed"] == pytest.approx(0.2)
  assert cfg.rewards["foot_impact_vel"].weight == pytest.approx(-0.15)
  assert cfg.rewards["foot_impact_vel"].params["v_0"] == pytest.approx(0.6)
  assert cfg.rewards["foot_impact_acc"].params["a_0"] == pytest.approx(75.0)
  assert load_env_cfg("CReF-G1-Flat").rewards["ang_vel_tracking"].weight == pytest.approx(2.5)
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


def test_heading_gate_and_anti_escape_stall_terminations() -> None:
  import math
  from types import SimpleNamespace

  from mjlab.tasks.velocity.mdp import UniformVelocityCommand

  from cref_mjlab.mdp.rewards import lin_vel_tracking_exp
  from cref_mjlab.mdp.terminations import StallTermination, heading_deviation_exceeded

  class _MockCmd(UniformVelocityCommand):
    def __init__(self) -> None:
      self.cfg = SimpleNamespace(heading_command=True)
      self.vel_command_b = torch.tensor(
        [[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.0]]
      )
      self.heading_target = torch.zeros(3)
      self.is_heading_env = torch.tensor([True, True, True])

  cmd = _MockCmd()
  # Env 0: aligned (0 deg), Env 1: turned 90 deg away, Env 2: standing (turned 120 deg -> ignored).
  robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_lin_vel_b=torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.0]]),
      heading_w=torch.tensor([0.0, 0.5 * math.pi, 2.0 * math.pi / 3.0]),
      root_link_pos_w=torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, 0.7], [0.0, 0.0, 0.7]]),
    )
  )
  mock_env = SimpleNamespace(
    num_envs=3,
    step_dt=0.02,
    device="cpu",
    scene={"robot": robot},
    command_manager=SimpleNamespace(
      get_command=lambda name: cmd.command,
      get_term=lambda name: cmd,
    ),
  )

  # Heading-gated lin_vel_tracking: env 0 gets 1.0, env 1 (90 deg off) gets 0.0, env 2 (standing) gets 1.0.
  rew = lin_vel_tracking_exp(mock_env, use_heading_gate=True)  # type: ignore[arg-type]
  assert torch.allclose(rew, torch.tensor([1.0, 0.0, 1.0]), atol=1e-5)

  # Heading deviation termination (> 75 deg): only moving env 1 terminates.
  hd = heading_deviation_exceeded(mock_env, max_heading_error_rad=math.radians(75.0))  # type: ignore[arg-type]
  assert torch.equal(hd, torch.tensor([False, True, False]))

  # Free curved-walking env (is_heading_env=False) bypasses both heading gate and termination.
  cmd.is_heading_env[1] = False
  rew_free = lin_vel_tracking_exp(mock_env, use_heading_gate=True)  # type: ignore[arg-type]
  assert torch.allclose(rew_free, torch.tensor([1.0, 1.0, 1.0]), atol=1e-5)
  hd_free = heading_deviation_exceeded(mock_env, max_heading_error_rad=math.radians(75.0))  # type: ignore[arg-type]
  assert torch.equal(hd_free, torch.tensor([False, False, False]))
  cmd.is_heading_env[1] = True

  # StallTermination over 0.10 s (5 steps): env 0 advances 0.5 m, env 1 stalls, env 2 stands.
  stall_cfg = SimpleNamespace(
    params={"command_name": "twist", "min_cmd_speed": 0.3, "window_s": 0.10, "min_displacement_m": 0.20}
  )
  stall = StallTermination(stall_cfg, mock_env)  # type: ignore[arg-type]
  for step in range(5):
    robot.data.root_link_pos_w[0, 0] = 0.1 * step
    assert torch.equal(stall(mock_env), torch.tensor([False, False, False]))  # type: ignore[arg-type]
  robot.data.root_link_pos_w[0, 0] = 0.5
  assert torch.equal(stall(mock_env), torch.tensor([False, True, False]))  # type: ignore[arg-type]


def test_anti_pivot_stance_cap_hip_yaw_straight_and_same_step_penalty() -> None:
  from types import SimpleNamespace

  from cref_mjlab.mdp.rewards import SameStepPenalty, hip_yaw_straight_penalty

  # 1. hip_yaw_straight_penalty: deadband +-0.12 rad when |wz| < 0.2, off when turning.
  class _Robot:
    def __init__(self) -> None:
      self.data = SimpleNamespace(
        joint_pos=torch.tensor([[0.10, -0.11], [0.32, -0.32], [0.40, -0.40]]),
        site_pos_w=torch.tensor(
          [
            [[0.30, 0.12, 0.0], [0.00, -0.12, 0.0]],  # env 0: overtake +0.30 m -> 0
            [[0.00, 0.12, 0.0], [0.00, -0.12, 0.0]],  # env 1: same-step 0.00 m -> full 1.0/dt
            [[0.00, 0.12, 0.0], [0.00, -0.12, 0.0]],  # env 2: turning (vx=0) -> 0
          ]
        ),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
      )

    def find_joints(self, names, preserve_order=True):
      del names, preserve_order
      return [0, 1], ("left_hip_yaw_joint", "right_hip_yaw_joint")

    def find_sites(self, names, preserve_order=True):
      del names, preserve_order
      return [0, 1], ("left_foot_center", "right_foot_center")

  cmd = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.0, 0.8]])
  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]] * 3)
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]] * 3)
  contact = SimpleNamespace(data=SimpleNamespace(force=planted))
  mock_env = SimpleNamespace(
    num_envs=3,
    step_dt=0.02,
    device="cpu",
    scene={"robot": _Robot(), "feet_ground_contact": contact},
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  hy = hip_yaw_straight_penalty(mock_env, deadband_rad=0.12, max_cmd_wz=0.2)  # type: ignore[arg-type]
  assert hy[0].item() == pytest.approx(0.0, abs=1e-6)
  assert hy[1].item() == pytest.approx(2.0 * (0.32 - 0.12) ** 2, abs=1e-6)
  assert hy[2].item() == pytest.approx(0.0, abs=1e-6)

  # 2. SameStepPenalty: initial grounded contact -> 6 air steps (0.12 s >= 0.10 s) -> touchdown.
  ss = SameStepPenalty(SimpleNamespace(params={"min_overtake_m": 0.12, "min_cmd_vx": 0.3}), mock_env)  # type: ignore[arg-type]
  assert torch.allclose(ss(mock_env), torch.zeros(3))  # type: ignore[arg-type]
  contact.data.force = left_air
  for _ in range(6):
    assert torch.allclose(ss(mock_env), torch.zeros(3))  # type: ignore[arg-type]
  contact.data.force = planted
  pen = ss(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(pen, torch.tensor([0.0, 1.0 / 0.02, 0.0]), atol=1e-4)

  # Sharp curved walking (vx=0.4, wz=0.8 >= max_cmd_wz=0.3) exempts non-climbing inner-foot landings.
  cmd_curve = torch.tensor([[0.6, 0.0, 0.0], [0.4, 0.0, 0.8], [0.0, 0.0, 0.8]])
  mock_env.command_manager = SimpleNamespace(get_command=lambda name: cmd_curve)
  contact.data.force = left_air
  for _ in range(6):
    ss(mock_env)  # type: ignore[arg-type]
  contact.data.force = planted
  assert torch.allclose(ss(mock_env), torch.zeros(3), atol=1e-4)  # type: ignore[arg-type]

  # 2b. SameStepPenalty staggered climb-up: climbing +0.20 m onto the SAME elevation as stance
  # foot with 0.14 m stagger (< 0.20 m stair_min_overtake_m) must be penalized, whereas flat
  # 0.14 m overtake (>= 0.12 m) and platform 0.25 m climb-up overtake (>= 0.20 m) pay 0.
  ss_climb = SameStepPenalty(
    SimpleNamespace(
      params={"min_overtake_m": 0.12, "stair_min_overtake_m": 0.20, "stair_elev_thresh_m": 0.04, "min_cmd_vx": 0.3}
    ),
    mock_env,  # type: ignore[arg-type]
  )
  robot_inst = mock_env.scene["robot"]
  cmd_fwd = torch.tensor([[0.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 0.0]])
  mock_env.command_manager = SimpleNamespace(get_command=lambda name: cmd_fwd)
  robot_inst.data.site_pos_w = torch.tensor(
    [
      [[0.00, 0.12, 0.00], [0.00, -0.12, 0.00]],
      [[0.00, 0.12, 0.00], [0.00, -0.12, 0.20]],
      [[0.00, 0.12, 0.00], [0.00, -0.12, 0.20]],
    ]
  )
  contact.data.force = planted
  ss_climb(mock_env)  # type: ignore[arg-type]
  contact.data.force = left_air
  for _ in range(6):
    ss_climb(mock_env)  # type: ignore[arg-type]
  robot_inst.data.site_pos_w = torch.tensor(
    [
      [[0.14, 0.12, 0.00], [0.00, -0.12, 0.00]],
      [[0.14, 0.12, 0.20], [0.00, -0.12, 0.20]],
      [[0.25, 0.12, 0.20], [0.00, -0.12, 0.20]],
    ]
  )
  contact.data.force = planted
  pen_climb = ss_climb(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(pen_climb, torch.tensor([0.0, (0.06 / 0.20) / 0.02, 0.0]), atol=1e-4)

  # 3. FeetContactReward max_stance_s cap drops credit when one foot stays planted too long,
  # and does NOT accumulate stance time during standing.
  fc = FeetContactReward(
    SimpleNamespace(params={"window_s": 0.02, "max_stance_s": 0.10}), mock_env  # type: ignore[arg-type]
  )
  cmd_stand = torch.zeros(3, 3)
  mock_env.command_manager = SimpleNamespace(get_command=lambda name: cmd_stand)
  for _ in range(10):  # 0.20 s standing (> 0.10 s) must NOT pre-fill stance timer
    assert torch.allclose(fc(mock_env), torch.ones(3))  # type: ignore[arg-type]
  mock_env.command_manager = SimpleNamespace(get_command=lambda name: cmd)
  contact.data.force = left_air
  fc(mock_env)  # step 1 (0.02 s, 2-step OR still double-stance)
  assert torch.allclose(fc(mock_env), torch.ones(3))  # step 2 (0.04 s <= 0.10 s -> single contact)
  for _ in range(4):  # push foot 1 stance past 0.10 s (0.06, 0.08, 0.10, 0.12 s)
    res = fc(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(res, torch.zeros(3))


def test_climb_same_step_termination_and_step_over_step_bonus() -> None:
  """Verify ClimbSameStepTermination and strict 3-level step-over-step foothold bonus."""
  from types import SimpleNamespace

  from cref_mjlab.mdp.foothold import FootholdPlacementReward
  from cref_mjlab.mdp.rewards import SameStepPenalty
  from cref_mjlab.mdp.terminations import ClimbSameStepTermination

  # 1. ClimbSameStepTermination across 3 envs:
  #    env 0: flat walking (never climbs -> count stays 0)
  #    env 1: alternating stair climb k -> k+2 (td_z != stance_z -> count stays 0)
  #    env 2: same-step stair climb k -> k+1 onto stance's tread -> terminates on 3rd time
  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]] * 3)
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]] * 3)
  contact = SimpleNamespace(data=SimpleNamespace(force=planted))
  robot = SimpleNamespace(
    find_sites=lambda names, preserve_order=True: ([0, 1], list(names)),
    data=SimpleNamespace(
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
      site_pos_w=torch.zeros(3, 2, 3),
    ),
  )
  cmd_fwd = torch.tensor([[0.6, 0.0, 0.0]] * 3)
  mock_env = SimpleNamespace(
    num_envs=3,
    device="cpu",
    step_dt=0.02,
    scene={"robot": robot, "feet_ground_contact": contact},
    command_manager=SimpleNamespace(get_command=lambda name: cmd_fwd),
  )
  term = ClimbSameStepTermination(
    SimpleNamespace(
      params={
        "max_count": 3,
        "stair_min_overtake_m": 0.20,
        "stair_elev_thresh_m": 0.035,
        "min_cmd_vx": 0.3,
        "min_air_time_s": 0.10,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )
  contact.data.force = planted
  assert not term(mock_env).any()  # type: ignore[arg-type]

  for step_idx in range(3):
    z0 = step_idx * 0.20
    # Liftoff positions
    robot.data.site_pos_w = torch.tensor(
      [
        [[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]],
        [[0.0, 0.12, z0], [0.30, -0.12, z0 + 0.20]],
        [[0.0, 0.12, z0], [0.30, -0.12, z0 + 0.20]],
      ]
    )
    contact.data.force = left_air
    for _ in range(6):
      assert not term(mock_env).any()  # type: ignore[arg-type]
    # Touchdown positions: env 0 flat, env 1 alternating k+2, env 2 same-step on k+1
    robot.data.site_pos_w = torch.tensor(
      [
        [[0.10, 0.12, 0.0], [0.0, -0.12, 0.0]],
        [[0.60, 0.12, z0 + 0.40], [0.30, -0.12, z0 + 0.20]],
        [[0.35, 0.12, z0 + 0.20], [0.30, -0.12, z0 + 0.20]],
      ]
    )
    contact.data.force = planted
    done = term(mock_env)  # type: ignore[arg-type]
    if step_idx < 2:
      assert not done.any()
    else:
      assert torch.equal(done, torch.tensor([False, False, True]))

  term.reset(torch.tensor([2]))
  assert term._same_step_count[2].item() == 0

  # 1b. Hop-swap evasion (other foot lifts off 20 ms early -> other_in_contact=False)
  # and simultaneous two-foot bunny-hop onto the same higher tread must BOTH be caught.
  both_air = torch.zeros(3, 2, 3)
  right_air = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, 0.0]]] * 3)
  term_hop = ClimbSameStepTermination(
    SimpleNamespace(
      params={
        "max_count": 1,
        "stair_min_overtake_m": 0.20,
        "stair_elev_thresh_m": 0.035,
        "min_cmd_vx": 0.3,
        "min_air_time_s": 0.10,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )
  ss_hop = SameStepPenalty(
    SimpleNamespace(
      params={
        "min_overtake_m": 0.12,
        "stair_min_overtake_m": 0.20,
        "stair_elev_thresh_m": 0.035,
        "min_cmd_vx": 0.3,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )
  # Spawn: env 0 flat, env 1 hop-swap (R planted on 0.20, L on 0.00), env 2 bunny-hop (both on 0.00).
  robot.data.site_pos_w = torch.tensor(
    [
      [[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]],
      [[0.0, 0.12, 0.0], [0.30, -0.12, 0.20]],
      [[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]],
    ]
  )
  contact.data.force = planted
  term_hop(mock_env)  # type: ignore[arg-type]
  ss_hop(mock_env)  # type: ignore[arg-type]
  # Swing phase: env 0 & 1 lift left foot; env 2 lifts both feet (bunny-hop).
  swing_force = torch.stack([left_air[0], left_air[1], both_air[2]], dim=0)
  contact.data.force = swing_force
  for _ in range(5):
    term_hop(mock_env)  # type: ignore[arg-type]
    ss_hop(mock_env)  # type: ignore[arg-type]
  # One frame before touchdown, env 1 lifts its right stance foot 3 cm (hop-swap exploit!).
  contact.data.force = torch.stack([left_air[0], both_air[1], both_air[2]], dim=0)
  term_hop(mock_env)  # type: ignore[arg-type]
  ss_hop(mock_env)  # type: ignore[arg-type]
  contact.data.force = torch.stack([left_air[0], both_air[1], both_air[2]], dim=0)
  term_hop(mock_env)  # type: ignore[arg-type]
  ss_hop(mock_env)  # type: ignore[arg-type]
  # Touchdown: env 0 flat step, env 1 L lands on 0.20 (+0.08 overtake) while R is airborne at 0.23,
  # env 2 both feet land together on 0.20 (bunny-hop).
  robot.data.site_pos_w = torch.tensor(
    [
      [[0.25, 0.12, 0.0], [0.0, -0.12, 0.0]],
      [[0.38, 0.12, 0.20], [0.30, -0.12, 0.23]],
      [[0.30, 0.12, 0.20], [0.30, -0.12, 0.20]],
    ]
  )
  contact.data.force = torch.stack([planted[0], right_air[1], planted[2]], dim=0)
  done_hop = term_hop(mock_env)  # type: ignore[arg-type]
  pen_hop = ss_hop(mock_env)  # type: ignore[arg-type]
  assert torch.equal(done_hop, torch.tensor([False, True, True]))
  assert pen_hop[0].item() == pytest.approx(0.0)
  assert pen_hop[1].item() == pytest.approx((0.12 / 0.20) / 0.02, rel=1e-3)
  assert pen_hop[2].item() == pytest.approx(2.0 / 0.02, rel=1e-3)

  # 2. FootholdPlacementReward climb_bonus_scale=3.0 only boosts strict z_lo < z_st < z_td.
  xs = torch.arange(15, dtype=torch.float32) * 0.04
  ys = (torch.arange(5, dtype=torch.float32) - 2.0) * 0.04
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  offsets = torch.stack([gx.flatten(), gy.flatten(), torch.zeros(gx.numel())], dim=-1)
  pts = offsets.unsqueeze(0).repeat(3, 2, 1)
  mock_ray = SimpleNamespace(
    _local_offsets=offsets,
    num_rays_per_frame=gx.numel(),
    data=SimpleNamespace(
      hit_pos_w=pts,
      distances=torch.ones(3, 2 * gx.numel()),
      frame_pos_w=torch.zeros(3, 2, 3),
      frame_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]] * 3),
    ),
  )
  fh_env = SimpleNamespace(
    num_envs=3,
    device="cpu",
    step_dt=0.02,
    scene={"robot": robot, "feet_ground_contact": contact, "foot_pointcloud": mock_ray},
    command_manager=SimpleNamespace(get_command=lambda name: cmd_fwd),
  )
  fh = FootholdPlacementReward(
    SimpleNamespace(params={"climb_bonus_scale": 3.0, "climb_elev_thresh_m": 0.035, "s_xz": 0.04}),
    fh_env,  # type: ignore[arg-type]
  )
  # Env 0: flat (lo=0, st=0, td=0) -> 1.0x
  # Env 1: same-step lead (lo=0, st=0, td=0.20) -> 1.0x
  # Env 2: true alternating climb (lo=0, st=0.20, td=0.40) -> 3.0x
  robot.data.site_pos_w = torch.tensor(
    [
      [[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]],
      [[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]],
      [[0.0, 0.12, 0.0], [0.30, -0.12, 0.20]],
    ]
  )
  contact.data.force = planted
  fh(fh_env)  # type: ignore[arg-type]
  contact.data.force = left_air
  for _ in range(11):  # 0.22 s air time (>= 0.20 s)
    fh(fh_env)  # type: ignore[arg-type]
  td_pos = torch.tensor(
    [
      [[0.30, 0.12, 0.0], [0.0, -0.12, 0.0]],
      [[0.30, 0.12, 0.20], [0.0, -0.12, 0.0]],
      [[0.60, 0.12, 0.40], [0.30, -0.12, 0.20]],
    ]
  )
  robot.data.site_pos_w = td_pos
  # Place exact candidate at each env's left-foot touchdown position so exp(-0/s) == 1.0.
  fh._cand_valid[:, 0, :] = False
  fh._cand_valid[:, 0, 0] = True
  fh._cand_pos_w[:, 0, 0] = td_pos[:, 0]
  contact.data.force = planted
  rew = fh(fh_env)  # type: ignore[arg-type]
  assert torch.allclose(rew, torch.tensor([1.0 / 0.02, 1.0 / 0.02, 3.0 / 0.02]), atol=1e-2)


def test_terrain_adaptive_lin_vel_z_and_flat_gait_symmetry() -> None:
  """Verify flat-amplified lin_vel_z and obstacle-exempt FlatGaitSymmetryPenalty."""
  from types import SimpleNamespace

  from cref_mjlab.mdp.rewards import FlatGaitSymmetryPenalty, joint_vel_l2, lin_vel_z_l2

  # 3 envs: env 0 flat, env 1 stairs (dz=0.20), env 2 gap (ray miss).
  hits_z = torch.zeros(3, 4)
  hits_z[1, 2:] = 0.20
  hit_pos_w = torch.stack([torch.zeros(3, 4), torch.zeros(3, 4), hits_z], dim=-1)
  dists = torch.ones(3, 4)
  dists[2, 3] = -1.0  # gap miss
  scan = SimpleNamespace(data=SimpleNamespace(hit_pos_w=hit_pos_w, distances=dists))
  class _Robot:
    def __init__(self) -> None:
      self.data = SimpleNamespace(
        root_link_lin_vel_b=torch.tensor([[0.0, 0.0, 0.5]] * 3),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
        # [left_knee, right_knee, left_hip_pitch, right_hip_pitch, left_ankle_p, right_ankle_p]
        joint_pos=torch.zeros(3, 6),
        joint_vel=torch.tensor([[2.0, 1.0, 0.0, 0.0, 0.0, 0.0]] * 3),
        site_pos_w=torch.tensor([[[0.0, 0.12, 0.14], [0.0, -0.12, 0.0]]] * 3),
        body_link_lin_vel_w=torch.tensor([[[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]] * 3),
      )

    def find_joints(self, names, preserve_order=True):
      if tuple(names) == ("left_hip_pitch_joint", "right_hip_pitch_joint"):
        return [2, 3], list(names)
      if tuple(names) == ("left_ankle_pitch_joint", "right_ankle_pitch_joint"):
        return [4, 5], list(names)
      return [0, 1], list(names)

    def find_bodies(self, names, preserve_order=True):
      return [0, 1], list(names)

    def find_sites(self, names, preserve_order=True):
      return [0, 1], list(names)

  robot = _Robot()
  foot_pc = SimpleNamespace(
    _local_offsets=torch.tensor([[0.0, 0.0, 1.5], [0.16, 0.0, 1.5]]),
    num_rays_per_frame=2,
    data=SimpleNamespace(
      hit_pos_w=torch.zeros(3, 4, 3),
      distances=torch.ones(3, 4),
    ),
  )
  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]] * 3)
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]] * 3)
  right_air = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, 0.0]]] * 3)
  contact = SimpleNamespace(data=SimpleNamespace(force=planted))
  cmd = torch.tensor([[0.6, 0.0, 0.0]] * 3)
  mock_env = SimpleNamespace(
    num_envs=3,
    device="cpu",
    step_dt=0.02,
    scene={
      "robot": robot,
      "terrain_scan": scan,
      "foot_pointcloud": foot_pc,
      "feet_ground_contact": contact,
    },
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  # 1. lin_vel_z_l2 & joint_vel_l2: amplified on flat (env 0), 1.0x on stairs (env 1) and gap (env 2).
  vz_pen = lin_vel_z_l2(mock_env, ray_sensor_name="terrain_scan", flat_scale=2.5)  # type: ignore[arg-type]
  assert torch.allclose(vz_pen, torch.tensor([2.5 * 0.25, 0.25, 0.25]), atol=1e-5)
  jv_pen = joint_vel_l2(mock_env, ray_sensor_name="terrain_scan", flat_scale=3.0)  # type: ignore[arg-type]
  assert torch.allclose(jv_pen, torch.tensor([3.0 * 5.0, 5.0, 5.0]), atol=1e-5)

  # 1b. FeetSwingClearanceReward flat upper-bound trapezoid:
  #     At 0.14 m lift (halfway between 0.10 and 0.18 m), flat env 0 decays to 0.5,
  #     while stairs (env 1) and gap (env 2) remain uncapped at 1.0.
  clr = FeetSwingClearanceReward(
    SimpleNamespace(
      params={
        "target_height_m": 0.08,
        "flat_target_height_m": 0.04,
        "flat_max_height_m": 0.10,
        "flat_decay_end_m": 0.18,
        "window_x_min": -0.08,
        "window_x_max": 0.35,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )
  contact.data.force = left_air
  clr(mock_env)  # prime 2-step contact_filt
  assert torch.allclose(clr(mock_env), torch.tensor([0.5, 1.0, 1.0]), atol=1e-5)
  # At 0.20 m (>= 0.18 m), flat env 0 drops to 0.0 while gap env 2 stays 1.0.
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.20], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(clr(mock_env), torch.tensor([0.0, 1.0, 1.0]), atol=1e-5)
  # At 0.08 m (inside [0.04, 0.10] sweet spot), flat env 0 gets full 1.0.
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.08], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(clr(mock_env), torch.tensor([1.0, 1.0, 1.0]), atol=1e-5)

  # 2. FlatGaitSymmetryPenalty:
  #    Left swings 0.20 s with peak knee 0.60 rad and all-negative hip pitch [-0.60, -0.10];
  #    right swings 0.30 s with peak knee 1.00 rad and hip pitch [-0.40, -0.30].
  #    Only flat env 0 is penalized; stairs (env 1) and gap (env 2) pay 0.
  sym = FlatGaitSymmetryPenalty(
    SimpleNamespace(
      params={
        "knee_deadband_rad": 0.05,
        "hip_deadband_rad": 0.05,
        "air_deadband_s": 0.03,
        "air_weight": 2.0,
        "min_air_time_s": 0.15,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )
  contact.data.force = planted
  assert torch.allclose(sym(mock_env), torch.zeros(3))  # type: ignore[arg-type]

  # Left swing: 10 steps (0.20 s), peak knee = 0.60, hip swings from -0.10 (max) to -0.60 (min).
  contact.data.force = left_air
  for step in range(10):
    hip_l = -0.10 if step < 5 else -0.60
    # Left ankle pitch swings from -0.10 (max) to -0.50 (min, toe-up dorsiflexion).
    ankle_l = -0.10 if step < 5 else -0.50
    robot.data.joint_pos = torch.tensor([[0.60, 0.20, hip_l, -0.10, ankle_l, -0.20]] * 3)
    assert torch.allclose(sym(mock_env), torch.zeros(3))  # type: ignore[arg-type]
  contact.data.force = planted
  assert torch.allclose(sym(mock_env), torch.zeros(3))  # first swing only -> no pair yet

  # Right swing: 15 steps (0.30 s), peak knee = 1.00, hip swings from -0.30 (max) to -0.40 (min).
  # |dk|=0.40 (>0.05 -> 0.35), |dhip_min|=0.20 (>0.05 -> 0.15), |dhip_max|=0.20 (>0.05 -> 0.15),
  # hip_diff = 0.5*(0.15 + 0.15) = 0.15, |dt|=0.10 (>0.03 -> 0.07).
  # Right ankle pitch swings [-0.20, -0.10]: |da_min|=0.30 (-> 0.25), |da_max|=0.0 (-> 0),
  # ankle_diff = 0.5*(0.25 + 0.0) = 0.125 (one-sided toe-up asymmetry).
  contact.data.force = right_air
  for step in range(15):
    hip_r = -0.30 if step < 7 else -0.40
    ankle_r = -0.10 if step < 7 else -0.20
    robot.data.joint_pos = torch.tensor([[0.20, 1.00, -0.10, hip_r, -0.20, ankle_r]] * 3)
    assert torch.allclose(sym(mock_env), torch.zeros(3))  # type: ignore[arg-type]
  contact.data.force = planted
  pen = sym(mock_env)  # type: ignore[arg-type]
  expected_env0 = (0.35 + 0.15 + 0.125 + 2.0 * 0.07) / 0.02
  assert torch.allclose(pen, torch.tensor([expected_env0, 0.0, 0.0]), atol=1e-3)

  # 3. Obstacle-exit transition: entering non-flat clears history so first flat step after
  #    an obstacle is not compared against stale swings.
  scan.data.hit_pos_w[0, 2:, 2] = 0.20  # env 0 briefly enters stairs
  sym(mock_env)  # type: ignore[arg-type]
  assert not sym._has_flat_swing[0].any()
  scan.data.hit_pos_w[0, 2:, 2] = 0.0  # env 0 back on flat
  contact.data.force = left_air
  robot.data.joint_pos = torch.tensor([[0.50, 0.20, -0.40, -0.10, -0.50, -0.20]] * 3)
  for _ in range(10):
    sym(mock_env)  # type: ignore[arg-type]
  contact.data.force = planted
  assert sym(mock_env)[0].item() == pytest.approx(0.0)  # type: ignore[arg-type]


def test_flat_excess_swing_height_penalty() -> None:
  """FlatExcessSwingHeightPenalty penalizes >max_height_m linearly on flat only."""
  from types import SimpleNamespace

  scan_hits = torch.zeros(3, 4, 3)
  scan_hits[1, 2:, 2] = 0.16  # env 1: stairs
  scan_dists = torch.ones(3, 4)
  scan_dists[2, 3] = -1.0  # env 2: gap ray miss
  scan = SimpleNamespace(data=SimpleNamespace(hit_pos_w=scan_hits, distances=scan_dists))

  foot_pc = SimpleNamespace(
    _local_offsets=torch.tensor([[0.0, 0.0, 0.0], [0.20, 0.0, 0.0]]),
    num_rays_per_frame=2,
    data=SimpleNamespace(
      hit_pos_w=torch.zeros(3, 4, 3),
      distances=torch.ones(3, 4),
    ),
  )

  robot = SimpleNamespace(
    find_sites=lambda names, preserve_order=True: ([0, 1], list(names)),
    data=SimpleNamespace(
      site_pos_w=torch.tensor([[[0.0, 0.12, 0.08], [0.0, -0.12, 0.0]]] * 3),
    ),
  )

  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]] * 3)
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]] * 3)
  contact = SimpleNamespace(data=SimpleNamespace(force=planted.clone()))
  cmd = torch.tensor([[0.6, 0.0, 0.0]] * 3)

  mock_env = SimpleNamespace(
    num_envs=3,
    device="cpu",
    step_dt=0.02,
    scene={
      "robot": robot,
      "terrain_scan": scan,
      "foot_pointcloud": foot_pc,
      "feet_ground_contact": contact,
    },
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  term = FlatExcessSwingHeightPenalty(
    SimpleNamespace(
      params={
        "max_height_m": 0.11,
        "window_x_min": -0.08,
        "window_x_max": 0.35,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )

  # Double-support and 1-step micro-unload produce 0.0 (2-step OR contact_filt).
  assert torch.allclose(term(mock_env), torch.zeros(3))  # type: ignore[arg-type]
  contact.data.force = left_air
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.25], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(term(mock_env), torch.zeros(3))  # type: ignore[arg-type]

  # Sustained single-support at 0.25 m: only flat env 0 is penalized (0.25 - 0.11 = 0.14 m).
  assert torch.allclose(term(mock_env), torch.tensor([0.14, 0.0, 0.0]), atol=1e-5)  # type: ignore[arg-type]

  # Non-vanishing linear gradient: 0.30 m gives 0.19 m (higher than 0.25 m).
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.30], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(term(mock_env), torch.tensor([0.19, 0.0, 0.0]), atol=1e-5)  # type: ignore[arg-type]

  # Natural flat lift (0.11 m) and in-place turning lift (0.08 m, vx=0, wz=0.6) pay 0.0.
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.11], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(term(mock_env), torch.zeros(3), atol=1e-5)  # type: ignore[arg-type]
  cmd = torch.tensor([[0.0, 0.0, 0.6]] * 3)
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.08], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(term(mock_env), torch.zeros(3), atol=1e-5)  # type: ignore[arg-type]

  # Standing command (||u_cmd|| < 0.1) pays 0.0 even if foot is high.
  cmd = torch.tensor([[0.0, 0.0, 0.0]] * 3)
  robot.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.25], [0.0, -0.12, 0.0]]] * 3)
  assert torch.allclose(term(mock_env), torch.zeros(3), atol=1e-5)  # type: ignore[arg-type]


def test_feet_air_time_flat_adaptive_deadband() -> None:
  """FeetAirTimeReward uses tighter [0.28, 0.42] s scaled deadband on flat and [0.40, 0.90] s on obstacles."""
  from types import SimpleNamespace

  scan_hits = torch.zeros(3, 4, 3)
  scan_hits[1, 2:, 2] = 0.16  # env 1: stairs
  scan_dists = torch.ones(3, 4)
  scan_dists[2, 3] = -1.0  # env 2: gap ray miss
  scan = SimpleNamespace(data=SimpleNamespace(hit_pos_w=scan_hits, distances=scan_dists))

  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]] * 3)
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]] * 3)
  contact = SimpleNamespace(data=SimpleNamespace(force=planted.clone()))
  cmd = torch.tensor([[0.8, 0.0, 0.0]] * 3)

  mock_env = SimpleNamespace(
    num_envs=3,
    device="cpu",
    step_dt=0.02,
    scene={"terrain_scan": scan, "feet_ground_contact": contact},
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  term = FeetAirTimeReward(
    SimpleNamespace(
      params={
        "threshold_s": 0.40,
        "max_air_time_s": 0.90,
        "overshoot_weight": 0.5,
        "flat_threshold_s": 0.28,
        "flat_max_air_time_s": 0.42,
        "flat_overshoot_weight": 1.0,
        "flat_scale": 1.4,
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )

  def _run_swing(air_steps: int) -> torch.Tensor:
    term.reset()
    contact.data.force = planted
    term(mock_env)  # type: ignore[arg-type]
    contact.data.force = left_air
    for _ in range(air_steps):
      term(mock_env)  # type: ignore[arg-type]
    contact.data.force = planted
    return term(mock_env)  # type: ignore[arg-type]

  # 11 air steps = 0.22 s: flat pays 1.4*(0.28-0.22)/dt; obstacles pay (0.40-0.22)/dt.
  pen_short = _run_swing(11)
  assert torch.allclose(
    pen_short,
    torch.tensor([1.4 * 0.06 / 0.02, 0.18 / 0.02, 0.18 / 0.02]),
    atol=1e-4,
  )

  # 16 air steps = 0.32 s: inside flat [0.28, 0.42] s (0.0); obstacles pay (0.40-0.32)/dt.
  pen_mid = _run_swing(16)
  assert torch.allclose(
    pen_mid,
    torch.tensor([0.0, 0.08 / 0.02, 0.08 / 0.02]),
    atol=1e-4,
  )

  # 24 air steps = 0.48 s: exceeds flat max 0.42 s (1.4*1.0*0.06/dt); obstacles pay 0.0.
  pen_long = _run_swing(24)
  assert torch.allclose(
    pen_long,
    torch.tensor([1.4 * 0.06 / 0.02, 0.0, 0.0]),
    atol=1e-4,
  )


def test_variable_posture_three_modes_and_terrain_adaptive_base_height() -> None:
  """Verify VariablePosturePenalty (standing/flat/rough) and flat/rough base_height targets."""
  import math
  from types import SimpleNamespace

  from mjlab.managers.scene_entity_config import SceneEntityCfg

  joint_names = (
    "left_hip_pitch_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "right_hip_pitch_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
  )

  # 4 envs:
  #   env 0: standing on flat
  #   env 1: moving straight on flat
  #   env 2: moving on stairs (dz = 0.20 m -> rough)
  #   env 3: in-place turning on flat (vx=0, wz=0.6 -> flat moving, NOT standing)
  scan_hits = torch.zeros(4, 4, 3)
  scan_hits[2, 2:, 2] = 0.20
  scan_dists = torch.ones(4, 4)
  scan = SimpleNamespace(data=SimpleNamespace(hit_pos_w=scan_hits, distances=scan_dists))

  q0 = torch.tensor([[-0.1, 0.0, 0.3, -0.1, 0.0, 0.3]] * 4)
  # Apply identical +0.20 rad hip_yaw deviation on both legs in every env.
  q_dev = q0.clone()
  q_dev[:, 1] = 0.20
  q_dev[:, 4] = -0.20

  class _Robot:
    def __init__(self) -> None:
      self.data = SimpleNamespace(
        joint_pos=q0.clone(),
        default_joint_pos=q0.clone(),
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.74]] * 4),
        body_link_pos_w=torch.zeros(4, 2, 3),
      )

    def find_joints(self, names, preserve_order=True):
      del names, preserve_order
      return list(range(len(joint_names))), list(joint_names)

    def find_bodies(self, names, preserve_order=True):
      del names, preserve_order
      return [0, 1], ("left_ankle_roll_link", "right_ankle_roll_link")

  robot = _Robot()
  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]] * 4)
  contact = SimpleNamespace(data=SimpleNamespace(force=planted))
  cmd = torch.tensor(
    [
      [0.0, 0.0, 0.0],  # env 0: standing
      [0.6, 0.0, 0.0],  # env 1: flat straight
      [0.6, 0.0, 0.0],  # env 2: rough stairs
      [0.0, 0.0, 0.6],  # env 3: flat in-place turn
    ]
  )
  mock_env = SimpleNamespace(
    num_envs=4,
    device="cpu",
    step_dt=0.02,
    scene={"robot": robot, "terrain_scan": scan, "feet_ground_contact": contact},
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  pose_term = VariablePosturePenalty(
    SimpleNamespace(
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names),
        "command_name": "twist",
        "u_s": 0.1,
        "ray_sensor_name": "terrain_scan",
        "flat_height_tol": 0.04,
        "std_standing": {r".*": 0.05},
        "std_flat": {r".*_hip_pitch_joint": 0.50, r".*_hip_yaw_joint": 0.15, r".*_knee_joint": 0.50},
        "std_rough": {r".*_hip_pitch_joint": 1.50, r".*_hip_yaw_joint": 0.22, r".*_knee_joint": 1.50},
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )

  # At default pose q0, bounded cost is strictly 0.0 across all regimes.
  assert torch.allclose(pose_term(mock_env), torch.zeros(4), atol=1e-6)  # type: ignore[arg-type]

  # Under identical +-0.20 rad hip_yaw deviation:
  #   standing (std=0.05) > flat straight == flat turn (std=0.15) > rough (std=0.22) > 0.
  robot.data.joint_pos = q_dev
  cost = pose_term(mock_env)  # type: ignore[arg-type]
  exp_stand = 1.0 - math.exp(-(2.0 * (0.20 / 0.05) ** 2) / 6.0)
  exp_flat = 1.0 - math.exp(-(2.0 * (0.20 / 0.15) ** 2) / 6.0)
  exp_rough = 1.0 - math.exp(-(2.0 * (0.20 / 0.22) ** 2) / 6.0)
  assert torch.allclose(cost, torch.tensor([exp_stand, exp_flat, exp_rough, exp_flat]), atol=1e-5)
  assert cost[0] > cost[1] > cost[2] > 0.0
  assert (cost < 1.0).all()

  # Per-regime reference poses: standing uses q0 (knee=0.30), moving (flat/rough) uses crouched
  # walking pose (knee=0.6851) so standing stays upright while flat walking penalizes 0-deg lockout.
  pose_ref_term = VariablePosturePenalty(
    SimpleNamespace(
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names),
        "command_name": "twist",
        "u_s": 0.1,
        "ray_sensor_name": "terrain_scan",
        "flat_height_tol": 0.04,
        "target_pos_standing": {
          r".*_hip_pitch_joint": -0.10,
          r".*_hip_yaw_joint": 0.0,
          r".*_knee_joint": 0.30,
        },
        "target_pos_flat": {
          r".*_hip_pitch_joint": -0.3245,
          r".*_hip_yaw_joint": 0.0,
          r".*_knee_joint": 0.6851,
        },
        "target_pos_rough": {
          r".*_hip_pitch_joint": -0.4129,
          r".*_hip_yaw_joint": 0.0,
          r".*_knee_joint": 0.8529,
        },
        "std_standing": {r".*": 0.05},
        "std_flat": {r".*_hip_pitch_joint": 0.50, r".*_hip_yaw_joint": 0.15, r".*_knee_joint": 0.50},
        "std_rough": {r".*_hip_pitch_joint": 1.50, r".*_hip_yaw_joint": 0.22, r".*_knee_joint": 1.50},
      }
    ),
    mock_env,  # type: ignore[arg-type]
  )
  # Env 0 (standing) at standing ref, envs 1 & 3 (flat) at flat ref, env 2 (rough) at rough ref -> 0.0.
  q_matched = torch.tensor(
    [
      [-0.10, 0.0, 0.30, -0.10, 0.0, 0.30],
      [-0.3245, 0.0, 0.6851, -0.3245, 0.0, 0.6851],
      [-0.4129, 0.0, 0.8529, -0.4129, 0.0, 0.8529],
      [-0.3245, 0.0, 0.6851, -0.3245, 0.0, 0.6851],
    ],
    dtype=torch.float32,
  )
  robot.data.joint_pos = q_matched
  assert torch.allclose(pose_ref_term(mock_env), torch.zeros(4), atol=1e-6)  # type: ignore[arg-type]
  # Straight-knee lockout (knee=0.0) on flat (env 1) incurs strictly higher cost than rough (env 2).
  robot.data.joint_pos = torch.zeros((4, 6), dtype=torch.float32)
  lockout_cost = pose_ref_term(mock_env)  # type: ignore[arg-type]
  assert lockout_cost[1] > lockout_cost[2] > 0.0

  # Validation: missing joint coverage raises ValueError.
  with pytest.raises(ValueError, match="did not cover all posture joints"):
    VariablePosturePenalty(
      SimpleNamespace(
        params={
          "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names),
          "std_standing": {r".*": 0.05},
          "std_flat": {r".*_hip_yaw_joint": 0.15},
          "std_rough": {r".*": 1.0},
        }
      ),
      mock_env,  # type: ignore[arg-type]
    )

  # Terrain-adaptive base_height_exp: flat envs peak at 0.74 m, rough env 2 peaks at 0.70 m.
  bh_at_74 = base_height_exp(
    mock_env,  # type: ignore[arg-type]
    target_height=0.70,
    flat_target_height=0.74,
    ray_sensor_name="terrain_scan",
    sigma=0.02,
  )
  assert bh_at_74[0].item() == pytest.approx(1.0, abs=1e-6)
  assert bh_at_74[1].item() == pytest.approx(1.0, abs=1e-6)
  assert bh_at_74[2].item() == pytest.approx(math.exp(-(0.04**2) / 0.02), abs=1e-5)
  assert bh_at_74[3].item() == pytest.approx(1.0, abs=1e-6)

  robot.data.root_link_pos_w[:, 2] = 0.70
  bh_at_70 = base_height_exp(
    mock_env,  # type: ignore[arg-type]
    target_height=0.70,
    flat_target_height=0.74,
    ray_sensor_name="terrain_scan",
    sigma=0.02,
  )
  assert bh_at_70[2].item() == pytest.approx(1.0, abs=1e-6)
  assert bh_at_70[1].item() == pytest.approx(math.exp(-(0.04**2) / 0.02), abs=1e-5)

  # 3-mode base_height_exp: standing (env 0) peaks at 0.7492 m even on rough terrain,
  # while flat walking (env 1) and in-place turning (env 3) peak at 0.72 m and rough (env 2) at 0.70 m.
  robot.data.root_link_pos_w[:, 2] = 0.7492
  bh_stand = base_height_exp(
    mock_env,  # type: ignore[arg-type]
    target_height=0.70,
    flat_target_height=0.72,
    standing_target_height=0.7492,
    command_name="twist",
    u_s=0.1,
    ray_sensor_name="terrain_scan",
    sigma=0.02,
  )
  assert bh_stand[0].item() == pytest.approx(1.0, abs=1e-6)
  assert bh_stand[1].item() == pytest.approx(math.exp(-((0.7492 - 0.72) ** 2) / 0.02), abs=1e-5)
  assert bh_stand[2].item() == pytest.approx(math.exp(-((0.7492 - 0.70) ** 2) / 0.02), abs=1e-5)
  assert bh_stand[3].item() == pytest.approx(math.exp(-((0.7492 - 0.72) ** 2) / 0.02), abs=1e-5)

  # Standing on rough terrain still targets 0.7492 m (standing takes precedence over rough).
  saved_scan_env0 = scan.data.hit_pos_w[0].clone()
  scan.data.hit_pos_w[0] = scan.data.hit_pos_w[2]
  bh_stand_rough = base_height_exp(
    mock_env,  # type: ignore[arg-type]
    target_height=0.70,
    flat_target_height=0.72,
    standing_target_height=0.7492,
    command_name="twist",
    u_s=0.1,
    ray_sensor_name="terrain_scan",
    sigma=0.02,
  )
  assert bh_stand_rough[0].item() == pytest.approx(1.0, abs=1e-6)
  scan.data.hit_pos_w[0] = saved_scan_env0

  # Verify standing std_standing in g1_cref_env_cfg does not saturate at walking crouch refs.
  from cref_mjlab.robots.g1 import (
    FLAT_WALK_POSE_REF,
    LOWER_BODY_JOINT_NAMES,
    ROUGH_WALK_POSE_REF,
    STANDING_POSE_REF,
    TARGET_STANDING_BASE_HEIGHT,
  )
  from cref_mjlab.tasks.g1_cref_env_cfg import make_g1_cref_env_cfg

  full_cfg = make_g1_cref_env_cfg(play=False)
  assert full_cfg.rewards["base_height"].params["standing_target_height"] == pytest.approx(
    TARGET_STANDING_BASE_HEIGHT
  )
  std_stand = full_cfg.rewards["pose"].params["std_standing"]
  import re

  def _lookup_std(jname: str) -> float:
    for pat, val in std_stand.items():
      if re.fullmatch(pat, jname):
        return float(val)
    raise AssertionError(f"Unmatched joint {jname}")

  for ref_pose in (FLAT_WALK_POSE_REF, ROUGH_WALK_POSE_REF):
    mean_norm_sq = sum(
      ((ref_pose[j] - STANDING_POSE_REF[j]) / _lookup_std(j)) ** 2
      for j in LOWER_BODY_JOINT_NAMES
    ) / len(LOWER_BODY_JOINT_NAMES)
    assert math.exp(-mean_norm_sq) > 0.15, (
      f"std_standing saturates (exp(-M)={math.exp(-mean_norm_sq):.3e}); "
      "standing policy can trap in crouched local minimum"
    )


def test_settled_stance_foothold_tracker_defeats_riser_brush_kick_pitch_and_slip() -> None:
  """Verify 5-layer settled-stance confirmation defeats riser brush, hard kick, pitch, and slip."""
  import math
  from types import SimpleNamespace

  from cref_mjlab.mdp.foothold import FootholdPlacementReward
  from cref_mjlab.mdp.rewards import SameStepPenalty
  from cref_mjlab.mdp.terminations import ClimbSameStepTermination

  xs = torch.arange(15, dtype=torch.float32) * 0.04
  ys = (torch.arange(5, dtype=torch.float32) - 2.0) * 0.04
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  offsets = torch.stack([gx.flatten(), gy.flatten(), torch.zeros(gx.numel())], dim=-1)

  def _make_suite(num_envs: int = 1):
    robot = SimpleNamespace(
      find_sites=lambda names, preserve_order=True: ([0, 1], list(names)),
      find_bodies=lambda names, preserve_order=True: ([0, 1], list(names)),
      data=SimpleNamespace(
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * num_envs),
        site_pos_w=torch.zeros(num_envs, 2, 3),
        body_link_pos_w=torch.zeros(num_envs, 2, 3),
        body_link_quat_w=torch.tensor(
          [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]] * num_envs
        ),
        body_link_lin_vel_w=torch.zeros(num_envs, 2, 3),
        body_link_ang_vel_w=torch.zeros(num_envs, 2, 3),
      ),
    )
    contact = SimpleNamespace(data=SimpleNamespace(force=torch.zeros(num_envs, 2, 3)))
    mock_ray = SimpleNamespace(
      _local_offsets=offsets,
      num_rays_per_frame=gx.numel(),
      data=SimpleNamespace(
        hit_pos_w=offsets.unsqueeze(0).repeat(num_envs, 2, 1),
        distances=torch.ones(num_envs, 2 * gx.numel()),
        frame_pos_w=torch.zeros(num_envs, 2, 3),
        frame_quat_w=torch.tensor(
          [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]] * num_envs
        ),
      ),
    )
    cmd = torch.tensor([[0.6, 0.0, 0.0]] * num_envs)
    env = SimpleNamespace(
      num_envs=num_envs,
      device="cpu",
      step_dt=0.02,
      scene={
        "robot": robot,
        "feet_ground_contact": contact,
        "foot_pointcloud": mock_ray,
      },
      command_manager=SimpleNamespace(get_command=lambda name: cmd),
    )
    ss = SameStepPenalty(
      SimpleNamespace(
        params={
          "min_overtake_m": 0.12,
          "stair_min_overtake_m": 0.20,
          "stair_elev_thresh_m": 0.035,
          "min_cmd_vx": 0.3,
          "min_air_time_s": 0.10,
          "confirm_force_n": 100.0,
          "vertical_force_ratio": 1.5,
        }
      ),
      env,  # type: ignore[arg-type]
    )
    term = ClimbSameStepTermination(
      SimpleNamespace(
        params={
          "max_count": 3,
          "stair_min_overtake_m": 0.20,
          "stair_elev_thresh_m": 0.035,
          "min_cmd_vx": 0.3,
          "min_air_time_s": 0.10,
          "confirm_force_n": 100.0,
          "vertical_force_ratio": 1.5,
        }
      ),
      env,  # type: ignore[arg-type]
    )
    fh = FootholdPlacementReward(
      SimpleNamespace(
        params={
          "climb_bonus_scale": 3.0,
          "climb_elev_thresh_m": 0.035,
          "s_xz": 0.04,
          "min_air_time_s": 0.20,
          "confirm_force_n": 100.0,
          "vertical_force_ratio": 1.5,
        }
      ),
      env,  # type: ignore[arg-type]
    )
    return env, robot, contact, ss, term, fh

  # --- Scenario 1 & 2: Light riser brush (-60 N) AND hard diagonal riser kick
  #     (Fx=-250 N, Fz=-250 N -> |-Fz|=250>=100 while stumble==0) at z_k+4.5 cm
  #     with 0.14 m stagger (<0.20 m stair threshold, >=0.12 m flat threshold).
  env, robot, contact, ss, term, fh = _make_suite(2)
  # Spawn: L on step k-1 (z=0.00), R on step k (z=0.20, x=0.30).
  robot.data.site_pos_w = torch.tensor(
    [
      [[0.00, 0.12, 0.00], [0.30, -0.12, 0.20]],
      [[0.00, 0.12, 0.00], [0.30, -0.12, 0.20]],
    ]
  )
  planted = torch.tensor([[[0.0, 0.0, -250.0], [0.0, 0.0, -250.0]]] * 2)
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -320.0]]] * 2)
  contact.data.force = planted
  ss(env)  # type: ignore[arg-type]
  term(env)  # type: ignore[arg-type]
  fh(env)  # type: ignore[arg-type]

  # Left swings for 11 steps (0.22 s >= 0.20 s).
  contact.data.force = left_air
  for _ in range(11):
    assert torch.allclose(ss(env), torch.zeros(2))  # type: ignore[arg-type]
    assert not term(env).any()  # type: ignore[arg-type]
    assert torch.allclose(fh(env), torch.zeros(2))  # type: ignore[arg-type]

  # Seed an exact candidate at tread k landing (0.44, 0.12, 0.20) to verify no 3x bonus leaks.
  tread_k_pos = torch.tensor([[0.44, 0.12, 0.20], [0.44, 0.12, 0.20]])
  fh._cand_valid[:, 0, :] = False
  fh._cand_valid[:, 0, 0] = True
  fh._cand_pos_w[:, 0, 0] = tread_k_pos

  # For 5 frames (0.10 s), env 0 scrapes riser k+1 (-60 N) and env 1 kicks riser k+1 hard
  # (Fx=-250 N, Fz=-250 N, mu=1.0) while left_foot_center is at z = 0.245 m (+4.5 cm > 3.5 cm).
  robot.data.site_pos_w = torch.tensor(
    [
      [[0.44, 0.12, 0.245], [0.30, -0.12, 0.20]],
      [[0.44, 0.12, 0.245], [0.30, -0.12, 0.20]],
    ]
  )
  riser_forces = torch.tensor(
    [
      [[40.0, 0.0, -60.0], [0.0, 0.0, -320.0]],
      [[-250.0, 0.0, -250.0], [0.0, 0.0, -320.0]],
    ]
  )
  contact.data.force = riser_forces
  # Confirm neither riser force triggers stumble_penalty (||F_xy|| <= 5 * |F_z|).
  assert torch.allclose(stumble_penalty(env), torch.zeros(2))  # type: ignore[arg-type]
  for _ in range(5):
    assert torch.allclose(ss(env), torch.zeros(2))  # type: ignore[arg-type]
    assert not term(env).any()  # type: ignore[arg-type]
    assert torch.allclose(fh(env), torch.zeros(2))  # type: ignore[arg-type]
  assert torch.equal(term._same_step_count, torch.zeros(2, dtype=torch.long))

  # Left foot slides down onto tread k (z=0.20, overtake=0.14 m < 0.20 m) and settles (-300 N).
  robot.data.site_pos_w[:, 0, 2] = 0.20
  contact.data.force = torch.tensor([[[0.0, 0.0, -300.0], [0.0, 0.0, -250.0]]] * 2)
  pen = ss(env)  # type: ignore[arg-type]
  term(env)  # type: ignore[arg-type]
  rew_fh = fh(env)  # type: ignore[arg-type]
  assert torch.allclose(pen, torch.tensor([(0.06 / 0.20) / 0.02] * 2), atol=1e-4)
  assert torch.equal(term._same_step_count, torch.tensor([1, 1]))
  # Same-step gets 1.0x (NOT leaked 3.0x).
  assert torch.allclose(rew_fh, torch.tensor([1.0 / 0.02, 1.0 / 0.02]), atol=1e-2)

  # --- Scenario 3: Upward-swing kick (Fz = +220 N) + 3-step (0.06 s < 0.10 s) bounce
  #     AND paused air_time anti-farming check (0.18 s swing + 4 brush frames stays 0.18 s < 0.20 s).
  env3, robot3, contact3, ss3, term3, fh3 = _make_suite(1)
  robot3.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.0], [0.30, -0.12, 0.20]]])
  contact3.data.force = torch.tensor([[[0.0, 0.0, -250.0], [0.0, 0.0, -250.0]]])
  ss3(env3)  # type: ignore[arg-type]
  term3(env3)  # type: ignore[arg-type]
  fh3(env3)  # type: ignore[arg-type]

  # 6 air steps (0.12 s >= 0.10 s, < 0.20 s) -> 2 frames upward kick (+220 N) -> 3 air steps (0.06 s).
  # Total airborne = 9 * 0.02 = 0.18 s (>= 0.10 s for same_step, < 0.20 s for foothold_placement!).
  contact3.data.force = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -320.0]]])
  for _ in range(6):
    ss3(env3)  # type: ignore[arg-type]
    term3(env3)  # type: ignore[arg-type]
    fh3(env3)  # type: ignore[arg-type]
  robot3.data.site_pos_w[:, 0] = torch.tensor([[0.40, 0.12, 0.25]])
  contact3.data.force = torch.tensor([[[0.0, 0.0, 220.0], [0.0, 0.0, -320.0]]])
  for _ in range(2):
    assert ss3(env3).item() == pytest.approx(0.0)  # type: ignore[arg-type]
    assert not term3(env3).any()  # type: ignore[arg-type]
    assert fh3(env3).item() == pytest.approx(0.0)  # type: ignore[arg-type]
  # 3-step (<0.10 s) bounce before settling on tread k (0.40, 0.12, 0.20).
  contact3.data.force = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -320.0]]])
  for _ in range(3):
    ss3(env3)  # type: ignore[arg-type]
    term3(env3)  # type: ignore[arg-type]
    fh3(env3)  # type: ignore[arg-type]
  fh3._cand_valid[:, 0, :] = False
  fh3._cand_valid[:, 0, 0] = True
  fh3._cand_pos_w[:, 0, 0] = torch.tensor([[0.40, 0.12, 0.20]])
  robot3.data.site_pos_w[:, 0] = torch.tensor([[0.40, 0.12, 0.20]])
  contact3.data.force = torch.tensor([[[0.0, 0.0, -300.0], [0.0, 0.0, -250.0]]])
  # Caught despite 0.06 s bounce, while paused air_time (0.18 s < 0.20 s) blocks foothold farming!
  assert ss3(env3).item() == pytest.approx((0.10 / 0.20) / 0.02, rel=1e-3)  # type: ignore[arg-type]
  term3(env3)  # type: ignore[arg-type]
  assert term3._same_step_count.item() == 1
  assert fh3(env3).item() == pytest.approx(0.0)  # type: ignore[arg-type]

  # --- Scenario 4 & 5: 28-deg toe-down pitched landing on a 7 cm low riser EVEN WITH
  #     0.80 m/s foot-scuffing / heel-slap velocity (proving z_sole recovers exact 0.07 m
  #     immediately so scuffing cannot evade confirmation, while restoring the next
  #     alternating climb's 3.0x foothold bonus!).
  env4, robot4, contact4, ss4, term4, fh4 = _make_suite(1)
  riser_low = 0.07
  pitch_rad = math.radians(28.0)
  q_pitch = torch.tensor([math.cos(0.5 * pitch_rad), 0.0, math.sin(0.5 * pitch_rad), 0.0])
  dz_pitch = 0.092 * math.sin(pitch_rad)  # +0.04319 m (> 0.035 m!)

  # Spawn: L on z=0.00, R on step 1 (z=0.07, x=0.30).
  robot4.data.site_pos_w = torch.tensor([[[0.0, 0.12, 0.0], [0.30, -0.12, riser_low]]])
  contact4.data.force = torch.tensor([[[0.0, 0.0, -250.0], [0.0, 0.0, -250.0]]])
  ss4(env4)  # type: ignore[arg-type]
  term4(env4)  # type: ignore[arg-type]
  fh4(env4)  # type: ignore[arg-type]

  contact4.data.force = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -320.0]]])
  for _ in range(11):
    ss4(env4)  # type: ignore[arg-type]
    term4(env4)  # type: ignore[arg-type]
    fh4(env4)  # type: ignore[arg-type]

  # L lands pitched 28 deg toe-down on step 1 (site.z = 0.07 + 0.0432 = 0.1132 m) while
  # scuffing/slapping at 0.80 m/s with -Fz = 260 N: z_sole recovers exact 0.07 m immediately!
  robot4.data.site_pos_w[:, 0] = torch.tensor([[0.42, 0.12, riser_low + dz_pitch]])
  robot4.data.body_link_quat_w[:, 0] = q_pitch
  robot4.data.body_link_lin_vel_w[:, 0] = torch.tensor([[0.50, 0.0, -0.62]])
  fh4._cand_valid[:, 0, :] = False
  fh4._cand_valid[:, 0, 0] = True
  fh4._cand_pos_w[:, 0, 0] = robot4.data.site_pos_w[:, 0]
  contact4.data.force = torch.tensor([[[0.0, 0.0, -260.0], [0.0, 0.0, -240.0]]])
  assert ss4(env4).item() == pytest.approx((0.08 / 0.20) / 0.02, rel=1e-3)  # type: ignore[arg-type]
  term4(env4)  # type: ignore[arg-type]
  assert term4._same_step_count.item() == 1
  assert fh4(env4).item() == pytest.approx(1.0 / 0.02, rel=1e-3)  # type: ignore[arg-type]

  # Now R steps to step 2 (z=0.14) while L stays on step 1 (z=0.07), then L performs a TRUE
  # alternating climb from step 1 (0.07) -> step 3 (0.21) when R is on step 2 (0.14, even on tiptoe!).
  contact4.data.force = torch.tensor([[[-320.0 * 0.0, 0.0, -320.0], [0.0, 0.0, 0.0]]])
  for _ in range(11):
    fh4(env4)  # type: ignore[arg-type]
  robot4.data.site_pos_w[:, 1] = torch.tensor([[0.60, -0.12, 2.0 * riser_low + dz_pitch]])
  robot4.data.body_link_quat_w[:, 1] = q_pitch
  fh4._cand_valid[:, 1, :] = False
  fh4._cand_valid[:, 1, 0] = True
  fh4._cand_pos_w[:, 1, 0] = robot4.data.site_pos_w[:, 1]
  contact4.data.force = torch.tensor([[[0.0, 0.0, -240.0], [0.0, 0.0, -260.0]]])
  fh4(env4)  # type: ignore[arg-type]  # R confirms on step 2 (z_sole = 0.14 m, NOT 0.1832 m!)

  # L swings from step 1 (0.07) -> step 3 (0.21): with pitch-corrupted 0.1832 m on R,
  # 0.21 - 0.1832 = 0.0268 < 0.035 would have ROBBED the 3.0x bonus; z_sole preserves 0.21 - 0.14 = 0.07 > 0.035!
  contact4.data.force = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -320.0]]])
  for _ in range(11):
    fh4(env4)  # type: ignore[arg-type]
  robot4.data.body_link_quat_w[:, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
  robot4.data.site_pos_w[:, 0] = torch.tensor([[0.90, 0.12, 3.0 * riser_low]])
  fh4._cand_valid[:, 0, :] = False
  fh4._cand_valid[:, 0, 0] = True
  fh4._cand_pos_w[:, 0, 0] = robot4.data.site_pos_w[:, 0]
  contact4.data.force = torch.tensor([[[0.0, 0.0, -260.0], [0.0, 0.0, -240.0]]])
  assert fh4(env4).item() == pytest.approx(3.0 / 0.02, rel=1e-3)  # type: ignore[arg-type]

  # --- Scenario 6: Nosing perch-and-slip (settles on step k+1 nosing z=0.40 m, then slips down
  #     onto step k z=0.20 m both continuously and via a <0.10 s drop without double-counting).
  env6, robot6, contact6, ss6, term6, fh6 = _make_suite(2)
  robot6.data.site_pos_w = torch.tensor(
    [
      [[0.0, 0.12, 0.00], [0.30, -0.12, 0.20]],
      [[0.0, 0.12, 0.00], [0.30, -0.12, 0.20]],
    ]
  )
  contact6.data.force = planted
  ss6(env6)  # type: ignore[arg-type]
  term6(env6)  # type: ignore[arg-type]
  fh6(env6)  # type: ignore[arg-type]

  contact6.data.force = left_air
  for _ in range(11):
    ss6(env6)  # type: ignore[arg-type]
    term6(env6)  # type: ignore[arg-type]
    fh6(env6)  # type: ignore[arg-type]

  # Both envs briefly settle on step k+1 nosing (x=0.48, z=0.40 -> looks like alternating step!).
  nosing_pos = torch.tensor([[0.48, 0.12, 0.40], [0.48, 0.12, 0.40]])
  robot6.data.site_pos_w[:, 0] = nosing_pos
  fh6._cand_valid[:, 0, :] = False
  fh6._cand_valid[:, 0, 0] = True
  fh6._cand_pos_w[:, 0, 0] = nosing_pos
  contact6.data.force = planted
  assert torch.allclose(ss6(env6), torch.zeros(2))  # type: ignore[arg-type]
  term6(env6)  # type: ignore[arg-type]
  assert torch.equal(term6._same_step_count, torch.zeros(2, dtype=torch.long))
  _ = fh6(env6)  # type: ignore[arg-type]

  # Env 0 slides continuously (>5 N); env 1 drops airborne for 3 steps (0.06 s < 0.10 s)
  # before both settle on tread k (x=0.38, z=0.20 -> overtake = 0.08 m < 0.20 m!).
  contact6.data.force = torch.stack([planted[0], left_air[1]], dim=0)
  for _ in range(3):
    ss6(env6)  # type: ignore[arg-type]
    term6(env6)  # type: ignore[arg-type]
    fh6(env6)  # type: ignore[arg-type]
  robot6.data.site_pos_w[:, 0] = torch.tensor([[0.38, 0.12, 0.20], [0.38, 0.12, 0.20]])
  contact6.data.force = planted
  pen_slip = ss6(env6)  # type: ignore[arg-type]
  term6(env6)  # type: ignore[arg-type]
  rew_slip = fh6(env6)  # type: ignore[arg-type]
  assert torch.allclose(pen_slip, torch.tensor([(0.12 / 0.20) / 0.02] * 2), atol=1e-4)
  assert torch.equal(term6._same_step_count, torch.tensor([1, 1]))
  # Slip-down re-confirmation never awards extra FootholdPlacementReward!
  assert torch.allclose(rew_slip, torch.zeros(2), atol=1e-6)
  assert torch.allclose(term6._tracker._last_pos[:, 0, 2], torch.tensor([0.20, 0.20]))
