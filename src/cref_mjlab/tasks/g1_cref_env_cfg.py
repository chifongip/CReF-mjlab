"""Environment configurations for Unitree G1 CReF locomotion and ablations."""

from __future__ import annotations

import math

import mujoco
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from cref_mjlab.mdp import (
  FeetAirTimeReward,
  FeetContactReward,
  FeetSwingClearanceReward,
  FlatExcessSwingHeightPenalty,
  FlatGaitSymmetryPenalty,
  FootholdPlacementReward,
  FootImpactAccReward,
  FootImpactVelReward,
  G1LowerBodyPdActionCfg,
  SameStepPenalty,
  VariablePosturePenalty,
  action_smoothness_l2,
  ang_vel_tracking_exp,
  ang_vel_xy_l2,
  ankle_pos_l2,
  base_height_exp,
  dof_pos_limits,
  dof_vel_limits,
  fcqr_foothold_penalty,
  feet_y_distance_exp,
  foot_slip_penalty,
  hip_pos_l2,
  joint_vel_l2,
  lin_vel_tracking_exp,
  lin_vel_z_l2,
  lower_body_joint_pos_rel,
  lower_body_joint_vel,
  orientation_exp,
  stumble_penalty,
  torso_ang_vel_xy_l2,
  torso_orientation_exp,
)
from cref_mjlab.mdp.commands import make_cref_command_cfg, make_cref_terrain_command_cfg
from cref_mjlab.mdp.curriculums import cref_terrain_levels_vel
from cref_mjlab.mdp.events import reset_root_state_tile_axis
from cref_mjlab.mdp.terminations import (
  ClimbSameStepTermination,
  StallTermination,
  bad_orientation,
  heading_deviation_exceeded,
  out_of_terrain_bounds,
  root_height_below_feet_threshold,
  time_out,
)
from cref_mjlab.robots.g1 import (
  FLAT_WALK_POSE_REF,
  G1_MODEL,
  ROUGH_WALK_POSE_REF,
  STANDING_POSE_REF,
  TARGET_FLAT_BASE_HEIGHT,
  TARGET_STANDING_BASE_HEIGHT,
  make_g1_cfg,
)
from cref_mjlab.sensors import (
  DepthObservationTerm,
  ElevatedGridPatternCfg,
  make_front_depth_camera_cfg,
)
from cref_mjlab.terrains import make_cref_train_terrain_cfg


def _configure_training_depth_clip_planes(spec: mujoco.MjSpec) -> None:
  """Tighten RenderContext zfar to 3.05 m (matching d_max=3.0 m) for faster BVH ray early-out.

  MuJoCo computes ``rc.zfar = spec.visual.map.zfar * spec.stat.extent``; the default
  132 m terrain extent yields ``zfar ≈ 6601 m``, causing sky/horizon rays to traverse the
  entire multi-tile BVH before being clipped to ``d_max = 3.0 m``. Offscreen video
  rendering overrides ``stat.extent`` to ~10 m (~30.5 m far plane), and play mode omits
  this hook so interactive Viser viewing keeps MuJoCo's default far clip.
  """
  spec.stat.extent = 1.0
  spec.visual.map.znear = 0.05
  spec.visual.map.zfar = 3.05


def make_g1_cref_env_cfg(
  play: bool = False,
  use_fcqr: bool = False,
  depth_self_occlusion: bool = True,
  flat_only: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 CReF depth-conditioned locomotion environment config."""
  cam_geom_groups = (0, 3) if depth_self_occlusion else (0,)
  sensors = (
    make_front_depth_camera_cfg(
      name="cam_front_depth",
      width=64,
      height=48,
      enabled_geom_groups=cam_geom_groups,
    ),
    RayCastSensorCfg(
      name="terrain_scan",
      frame=ObjRef(type="body", name="pelvis", entity="robot"),
      ray_alignment="yaw",
      pattern=ElevatedGridPatternCfg(
        size=(1.6, 1.0),
        resolution=0.1,
        offset=(0.2, 0.0),
        z_offset=1.0,
        direction=(0.0, 0.0, -1.0),
      ),
      max_distance=6.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      debug_vis=False,
    ),
    RayCastSensorCfg(
      name="foot_pointcloud",
      frame=(
        ObjRef(type="site", name="left_foot_center", entity="robot"),
        ObjRef(type="site", name="right_foot_center", entity="robot"),
      ),
      ray_alignment="yaw",
      pattern=ElevatedGridPatternCfg(
        size=(1.68, 0.24),
        resolution=0.04,
        offset=(0.76, 0.0),
        z_offset=1.5,
        direction=(0.0, 0.0, -1.0),
      ),
      max_distance=4.0,
      exclude_parent_body=True,
      include_geom_groups=(0,),
      debug_vis=False,
    ),
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(
        mode="subtree",
        pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    ),
  )

  # Proprioceptive terms (Eq. 2): [omega_t, r_t^grav, u_t^cmd, q_t - q_0, qdot_t, a_{t-1}] = 54-d.
  # Standard Isaac Gym / RPL-mjlab scales (ang_vel=0.25, joint_vel=0.05) keep inputs O(1);
  # MJLab applies noise prior to scaling.
  proprio_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.base_ang_vel,
      noise=Unoise(n_min=-0.2, n_max=0.2),
      scale=0.25,
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=lower_body_joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=lower_body_joint_vel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
      scale=0.05,
    ),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
  }

  # Noise-free critic observation terms (Eq. 3): [o_t^p, v_t, m_t] = 244-d.
  critic_terms = {
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, scale=0.25),
    "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
    "command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(func=lower_body_joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=lower_body_joint_vel, scale=0.05),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "terrain_height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      scale=1.0,
    ),
  }

  observations = {
    "proprio": ObservationGroupCfg(
      terms=proprio_terms,
      concatenate_terms=True,
      enable_corruption=True,
    ),
    "depth": ObservationGroupCfg(
      terms={
        "front_depth": ObservationTermCfg(
          func=DepthObservationTerm,
          params={
            "sensor_name": "cam_front_depth",
            "update_hz": 20.0,
            "near_clip": 0.1,
            "d_max": 3.0,
          },
        )
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "priv_base_lin_vel": ObservationGroupCfg(
      terms={"base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel)},
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "priv_terrain_scan": ObservationGroupCfg(
      terms={
        "terrain_height_scan": ObservationTermCfg(
          func=envs_mdp.height_scan,
          params={"sensor_name": "terrain_scan"},
          scale=1.0,
        )
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  # All 21 Table I reward terms plus G1 torso stability, swing clearance, and edge-contact shaping.
  rewards: dict[str, RewardTermCfg] = {
    "lin_vel_tracking": RewardTermCfg(
      func=lin_vel_tracking_exp,
      weight=2.5,
      params={
        "command_name": "twist",
        "sigma_v": 0.25,
        "v_s": 0.2,
        "use_heading_gate": not flat_only,
      },
    ),
    "ang_vel_tracking": RewardTermCfg(
      func=ang_vel_tracking_exp,
      weight=2.5,
      params={"command_name": "twist", "sigma_omega": 0.25},
    ),
    "orientation": RewardTermCfg(
      func=orientation_exp,
      weight=1.0,
      params={"sigma": 0.05},
    ),
    "torso_orientation": RewardTermCfg(
      func=torso_orientation_exp,
      weight=1.0,
      params={"sigma": 0.05},
    ),
    "feet_contact": RewardTermCfg(
      func=FeetContactReward,
      weight=1.5,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "u_s": 0.1,
        "window_s": 0.2,
        "max_stance_s": 1.2,
      },
    ),
    "feet_swing_clearance": RewardTermCfg(
      func=FeetSwingClearanceReward,
      weight=0.2,
      params={
        "sensor_name": "feet_ground_contact",
        "ray_sensor_name": "foot_pointcloud",
        "command_name": "twist",
        "u_s": 0.1,
        "target_height_m": 0.08,
        "flat_target_height_m": 0.05,
        "flat_max_height_m": 0.10,
        "flat_decay_end_m": 0.14,
        "flat_ray_sensor_name": "terrain_scan",
        "flat_height_tol": 0.04,
        "obstacle_height_thresh_m": 0.02,
        "window_x_min": -0.08,
        "window_x_max": 0.35,
        "min_progress_speed": 0.2,
        "force_threshold": 1.0,
      },
    ),
    "flat_swing_height": RewardTermCfg(
      func=FlatExcessSwingHeightPenalty,
      weight=-5.0,
      params={
        "sensor_name": "feet_ground_contact",
        "ray_sensor_name": "foot_pointcloud",
        "flat_ray_sensor_name": "terrain_scan",
        "command_name": "twist",
        "u_s": 0.1,
        "max_height_m": 0.11,
        "flat_height_tol": 0.04,
        "obstacle_height_thresh_m": 0.02,
        "window_x_min": -0.08,
        "window_x_max": 0.35,
        "force_threshold": 1.0,
      },
    ),
    "feet_y_distance": RewardTermCfg(func=feet_y_distance_exp, weight=0.5),
    "base_height": RewardTermCfg(
      func=base_height_exp,
      weight=0.8,
      params={
        "sensor_name": "feet_ground_contact",
        "flat_target_height": TARGET_FLAT_BASE_HEIGHT,
        "standing_target_height": TARGET_STANDING_BASE_HEIGHT,
        "command_name": "twist",
        "u_s": 0.1,
        "ray_sensor_name": "terrain_scan",
        "flat_height_tol": 0.04,
        "sigma": 0.02,
      },
    ),
    "lin_vel_z": RewardTermCfg(
      func=lin_vel_z_l2,
      weight=-0.4,
      params={
        "ray_sensor_name": "terrain_scan",
        "flat_scale": 2.5,
        "flat_height_tol": 0.04,
      },
    ),
    "ang_vel_xy": RewardTermCfg(func=ang_vel_xy_l2, weight=-0.05),
    "torso_ang_vel_xy": RewardTermCfg(func=torso_ang_vel_xy_l2, weight=-0.2),
    "joint_vel": RewardTermCfg(
      func=joint_vel_l2,
      weight=-3e-4,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=tuple(G1_MODEL["lower_body_joint_names"])),
        "ray_sensor_name": "terrain_scan",
        "flat_scale": 1.0,
        "flat_height_tol": 0.04,
      },
    ),
    "action_rate": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.01),
    "action_smoothness": RewardTermCfg(func=action_smoothness_l2, weight=-0.01),
    "feet_air_time": RewardTermCfg(
      func=FeetAirTimeReward,
      weight=-0.75,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "u_s": 0.1,
        "threshold_s": 0.4,
        "max_air_time_s": 0.9,
        "overshoot_weight": 0.5,
        "flat_threshold_s": 0.28,
        "flat_max_air_time_s": 0.42,
        "flat_overshoot_weight": 1.0,
        "flat_scale": 1.4,
        "flat_ray_sensor_name": "terrain_scan",
        "flat_height_tol": 0.04,
        "force_threshold": 1.0,
      },
    ),
    "foot_slip": RewardTermCfg(
      func=foot_slip_penalty,
      weight=-1.0,
      params={
        "sensor_name": "feet_ground_contact",
        "force_threshold": 5.0,
        "yaw_weight": 0.20,
      },
    ),
    "foot_impact_acc": RewardTermCfg(
      func=FootImpactAccReward,
      weight=-0.5,
      params={"sensor_name": "feet_ground_contact", "a_0": 75.0},
    ),
    "foot_impact_vel": RewardTermCfg(
      func=FootImpactVelReward,
      weight=-0.15,
      params={
        "sensor_name": "feet_ground_contact",
        "v_0": 0.6,
        "force_threshold": 1.0,
      },
    ),
    "dof_pos_limits": RewardTermCfg(func=dof_pos_limits, weight=-10.0),
    "dof_vel_limits": RewardTermCfg(func=dof_vel_limits, weight=-0.6),
    "hip_pos": RewardTermCfg(func=hip_pos_l2, weight=-1.5),
    "ankle_pos": RewardTermCfg(func=ankle_pos_l2, weight=-2.0),
    "pose": RewardTermCfg(
      func=VariablePosturePenalty,
      weight=-2.0,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=tuple(G1_MODEL["lower_body_joint_names"])
        ),
        "command_name": "twist",
        "u_s": 0.1,
        "ray_sensor_name": "terrain_scan",
        "flat_height_tol": 0.04,
        "target_pos_standing": STANDING_POSE_REF,
        "target_pos_flat": FLAT_WALK_POSE_REF,
        "target_pos_rough": ROUGH_WALK_POSE_REF,
        "std_standing": {
          r".*_hip_pitch_joint": 0.20,
          r".*_hip_roll_joint": 0.12,
          r".*_hip_yaw_joint": 0.12,
          r".*_knee_joint": 0.20,
          r".*_ankle_pitch_joint": 0.20,
          r".*_ankle_roll_joint": 0.12,
          r"waist_.*_joint": 0.12,
        },
        "std_flat": {
          r".*_hip_pitch_joint": 0.50,
          r".*_hip_roll_joint": 0.15,
          r".*_hip_yaw_joint": 0.15,
          r".*_knee_joint": 0.50,
          r".*_ankle_pitch_joint": 0.25,
          r".*_ankle_roll_joint": 0.12,
          r"waist_yaw_joint": 0.15,
          r"waist_(roll|pitch)_joint": 0.10,
        },
        "std_rough": {
          r".*_hip_pitch_joint": 1.50,
          r".*_hip_roll_joint": 0.50,
          r".*_hip_yaw_joint": 0.22,
          r".*_knee_joint": 1.50,
          r".*_ankle_pitch_joint": 1.00,
          r".*_ankle_roll_joint": 0.40,
          r"waist_.*_joint": 0.30,
        },
      },
    ),
    "same_step": RewardTermCfg(
      func=SameStepPenalty,
      weight=-0.50,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "min_overtake_m": 0.12,
        "stair_min_overtake_m": 0.20,
        "stair_elev_thresh_m": 0.035,
        "min_cmd_vx": 0.3,
        "max_cmd_wz": 0.3,
        "min_air_time_s": 0.10,
        "force_threshold": 5.0,
        "confirm_force_n": 100.0,
        "vertical_force_ratio": 1.5,
      },
    ),
    "flat_gait_symmetry": RewardTermCfg(
      func=FlatGaitSymmetryPenalty,
      weight=-0.50,
      params={
        "sensor_name": "feet_ground_contact",
        "ray_sensor_name": "terrain_scan",
        "command_name": "twist",
        "flat_height_tol": 0.04,
        "min_cmd_vx": 0.3,
        "max_cmd_wz": 0.2,
        "min_air_time_s": 0.15,
        "knee_deadband_rad": 0.05,
        "hip_deadband_rad": 0.05,
        "ankle_deadband_rad": 0.05,
        "air_deadband_s": 0.03,
        "air_weight": 2.0,
        "force_threshold": 5.0,
      },
    ),
    "stumble": RewardTermCfg(
      func=stumble_penalty,
      weight=-10.0,
      params={"sensor_name": "feet_ground_contact"},
    ),
  }
  if use_fcqr:
    rewards["foothold_fcqr"] = RewardTermCfg(
      func=fcqr_foothold_penalty,
      weight=-2.0,
      params={
        "ray_sensor_name": "foot_pointcloud",
        "contact_sensor_name": "feet_ground_contact",
      },
    )
  else:
    rewards["foothold_placement"] = RewardTermCfg(
      func=FootholdPlacementReward,
      weight=0.25,
      params={
        "ray_sensor_name": "foot_pointcloud",
        "contact_sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "recess_margin": 0.55,
        "s_xz": 0.04,
        "min_cmd_speed": 0.1,
        "min_air_time_s": 0.20,
        "forward_margin_max": 0.15,
        "climb_bonus_scale": 3.0,
        "climb_elev_thresh_m": 0.035,
        "contact_force_threshold": 5.0,
        "confirm_force_n": 100.0,
        "vertical_force_ratio": 1.5,
        "min_points_per_window": 21,
        "debug_vis": False,
      },
    )
    rewards["foot_edge_contact"] = RewardTermCfg(
      func=fcqr_foothold_penalty,
      weight=-3.0,
      params={
        "ray_sensor_name": "foot_pointcloud",
        "contact_sensor_name": "feet_ground_contact",
        # G1 sole spans x in [-0.104, 0.102] m and y in [-0.036, 0.036] m about the
        # foot-center site; on the 0.04 m grid this selects a 5 x 3 = 15-ray footprint.
        "footprint_x_range": (-0.10, 0.10),
        "footprint_y_range": (-0.04, 0.04),
        "drop_only": True,
      },
    )

  events = {
    "reset_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.6, 0.6),
          "y": (-0.6, 0.6),
          "z": (0.0, 0.02),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "push_robot": EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 10.0),
      params={
        "velocity_range": {
          "x": (-0.4, 0.4),
          "y": (-0.4, 0.4),
          "z": (-0.2, 0.2),
          "roll": (-0.3, 0.3),
          "pitch": (-0.3, 0.3),
          "yaw": (-0.4, 0.4),
        },
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", geom_names=(r"^(left|right)_foot[1-7]_collision$",)
        ),
        "operation": "abs",
        "ranges": (0.4, 1.2),
        "shared_random": True,
      },
    ),
    "base_inertia": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "alpha_range": (-0.08, 0.08),
        "t1_range": (-0.025, 0.025),
        "t2_range": (-0.025, 0.025),
        "t3_range": (-0.03, 0.03),
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=bad_orientation, params={"limit_angle": 1.2}
    ),
    "root_height_below_feet": TerminationTermCfg(
      func=root_height_below_feet_threshold, params={"min_rel_height": 0.35}
    ),
  }
  if flat_only:
    terrain_cfg = TerrainEntityCfg(terrain_type="plane")
    curriculum: dict[str, CurriculumTermCfg] = {}
    command_cfg = make_cref_command_cfg()
  else:
    terrain_cfg = make_cref_train_terrain_cfg()
    command_cfg = make_cref_terrain_command_cfg()
    # Face a tile axis with a 1.4-1.6 m run-up so concentric obstacles are crossed
    # head-on; CReFTerrainVelocityCommand locks the heading target to this spawn yaw.
    events["reset_base"] = EventTermCfg(
      func=reset_root_state_tile_axis,
      mode="reset",
      params={
        "back_offset_m": 0.6,
        "lateral_range_m": (-0.25, 0.25),
        "yaw_jitter_rad": math.radians(15.0),
        "z_range_m": (0.0, 0.02),
      },
    )
    terminations["out_of_terrain_bounds"] = TerminationTermCfg(
      func=out_of_terrain_bounds, time_out=True
    )
    terminations["heading_deviation"] = TerminationTermCfg(
      func=heading_deviation_exceeded,
      params={
        "command_name": "twist",
        "max_heading_error_rad": math.radians(75.0),
        "min_cmd_speed": 0.1,
      },
    )
    terminations["stalled"] = TerminationTermCfg(
      func=StallTermination,
      params={
        "command_name": "twist",
        "min_cmd_speed": 0.3,
        "window_s": 3.5,
        "min_displacement_m": 0.35,
      },
    )
    terminations["climb_same_step"] = TerminationTermCfg(
      func=ClimbSameStepTermination,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "max_count": 3,
        "stair_min_overtake_m": 0.20,
        "stair_elev_thresh_m": 0.035,
        "min_cmd_vx": 0.3,
        "min_air_time_s": 0.10,
        "force_threshold": 5.0,
        "confirm_force_n": 100.0,
        "vertical_force_ratio": 1.5,
      },
    )
    curriculum = {
      "terrain_levels": CurriculumTermCfg(
        func=cref_terrain_levels_vel,
        params={"command_name": "twist"},
      ),
    }

  cfg = ManagerBasedRlEnvCfg(
    decimation=int(G1_MODEL["control_decimation"]),
    episode_length_s=20.0,
    scene=SceneCfg(
      num_envs=4096,
      env_spacing=2.5,
      entities={"robot": make_g1_cfg()},
      terrain=terrain_cfg,
      sensors=sensors,
      spec_fn=None if play else _configure_training_depth_clip_planes,
    ),
    observations=observations,
    actions={"lower_body_pos": G1LowerBodyPdActionCfg(entity_name="robot")},
    commands={"twist": command_cfg},
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    sim=SimulationCfg(
      nconmax=96,
      njmax=512,
      nccdmax=4,
      contact_sensor_maxmatch=64,
      mujoco=MujocoCfg(
        timestep=float(G1_MODEL["physics_dt_s"]),
        ccd_iterations=50,
      ),
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
      reward_bar_max_terms=25,
    ),
  )

  if play:
    cfg.scene.num_envs = 1
    cfg.episode_length_s = int(1e9)
    cfg.observations["proprio"].enable_corruption = False
    if "foothold_placement" in cfg.rewards:
      cfg.rewards["foothold_placement"].params["debug_vis"] = True
    cfg.events.pop("push_robot", None)
    if not flat_only:
      cfg.events = {
        "randomize_terrain": EventTermCfg(
          func=envs_mdp.randomize_terrain,
          mode="reset",
          params={},
        ),
        **cfg.events,
      }
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations.pop("heading_deviation", None)
    cfg.terminations.pop("stalled", None)
    cfg.terminations.pop("climb_same_step", None)
    cfg.curriculum = {}
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_rows = 4
      cfg.scene.terrain.terrain_generator.num_cols = len(
        cfg.scene.terrain.terrain_generator.sub_terrains
      )

  return cfg
