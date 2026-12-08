"""Tests for Unitree G1 spec, standing kinematics, PD control, and cam_front_depth."""

from __future__ import annotations

import hashlib

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import cref_mjlab.tasks  # noqa: F401
from cref_mjlab.robots import (
  ALL_JOINT_NAMES,
  CAM_FRONT_DEPTH_QUAT,
  G1_MODEL,
  LOWER_BODY_JOINT_NAMES,
  TARGET_BASE_HEIGHT,
  TARGET_FEET_Y_DISTANCE,
  build_g1_spec,
)
from cref_mjlab.robots.g1 import G1_ASSET_DIR
from cref_mjlab.sensors.depth_buffer import normalize_depth_tensor


def test_g1_urdf_sha256_and_spec_kinematics() -> None:
  urdf_path = G1_ASSET_DIR / "g1_29dof_rev_1_0.urdf"
  assert hashlib.sha256(urdf_path.read_bytes()).hexdigest() == G1_MODEL["urdf_sha256"]

  spec = build_g1_spec()
  model = spec.compile()
  data = mujoco.MjData(model)

  data.qpos[:3] = G1_MODEL["root_position"]
  x, y, z, w = G1_MODEL["root_orientation_xyzw"]
  data.qpos[3:7] = [w, x, y, z]
  for name, val in zip(ALL_JOINT_NAMES, G1_MODEL["standing_joint_position_rad"], strict=True):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    data.qpos[model.jnt_qposadr[jid]] = val
  mujoco.mj_forward(model, data)

  l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
  r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
  p_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

  rel_height = data.xpos[p_id, 2] - 0.5 * (data.xpos[l_id, 2] + data.xpos[r_id, 2])
  feet_y = abs(data.xpos[l_id, 1] - data.xpos[r_id, 1])

  # Standing pose sits ~0.75 m above ankle (near straight-leg 0.757 m); locomotion target is 0.70 m.
  assert rel_height == pytest.approx(0.75, abs=0.01)
  assert TARGET_BASE_HEIGHT == pytest.approx(0.70)
  assert feet_y == pytest.approx(TARGET_FEET_Y_DISTANCE, abs=0.01)

  # Check foot center sites & all 7 named foot capsule collision geoms per side.
  for side in ("left", "right"):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_foot_center")
    assert sid >= 0
    foot_geom_ids = [
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot{idx}_collision")
      for idx in range(1, 8)
    ]
    assert all(gid >= 0 for gid in foot_geom_ids)
    for gid in foot_geom_ids:
      assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CAPSULE
      assert model.geom_size[gid, 0] == pytest.approx(0.01, abs=1e-6)
      assert int(model.geom_condim[gid]) == 3
      assert int(model.geom_priority[gid]) == 1

  # Expect 33 analytic primitive collision geoms (19 body/limb + 14 foot capsules) and 4 excludes,
  # all in group 3 with zero STL collision meshes and zero visual geoms in terrain group 0.
  collision_geoms = [i for i in range(model.ngeom) if model.geom_contype[i]]
  assert len(collision_geoms) == 33
  assert model.nexclude == 4
  assert data.ncon == 0
  for i in range(model.ngeom):
    if model.geom_contype[i]:
      assert int(model.geom_group[i]) == 3
      assert int(model.geom_type[i]) in (
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
      )
    else:
      assert int(model.geom_group[i]) != 0


def test_depth_camera_pitch_is_50_deg_downward() -> None:
  import math

  import numpy as np
  from scipy.spatial.transform import Rotation

  w, x, y, z = CAM_FRONT_DEPTH_QUAT
  rot = Rotation.from_quat([x, y, z, w]).as_matrix()
  look = rot @ np.array([0.0, 0.0, -1.0])
  expected = np.array([math.cos(math.radians(50.0)), 0.0, -math.sin(math.radians(50.0))])
  assert np.allclose(look, expected, atol=1e-4)
  pitch_deg = math.degrees(math.asin(-float(look[2])))
  assert pitch_deg == pytest.approx(50.0, abs=1e-2)


def test_depth_normalization_remaps_misses() -> None:
  raw = torch.tensor([[[[0.0], [0.05], [1.5], [4.5]]]], dtype=torch.float32)
  norm = normalize_depth_tensor(raw, near_clip=0.1, d_max=3.0)
  assert norm.shape == (1, 1, 1, 4)
  expected = torch.tensor([[[[0.5, 0.1 / 3.0 - 0.5, 1.5 / 3.0 - 0.5, 0.5]]]])
  assert torch.allclose(norm, expected, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJLab sim")
def test_cam_front_depth_unobstructed_and_20hz_cadence() -> None:
  cfg = load_env_cfg("CReF-G1-Full", play=True)
  cfg.scene.num_envs = 4
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.terminations.pop("out_of_terrain_bounds", None)

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  obs, _ = env.reset()
  assert obs["proprio"].shape == (4, 54)
  assert obs["depth"].shape == (4, 1, 48, 64)
  assert obs["critic"].shape == (4, 244)
  assert obs["priv_base_lin_vel"].shape == (4, 3)

  # Check raw depth camera sees the ground plane ahead with zero near-lens clipping
  # (only ~11% natural self-occlusion from robot thighs/hands at 0.16-0.40 m).
  raw_depth = env.scene["cam_front_depth"].data.depth
  assert raw_depth is not None
  positive = raw_depth[raw_depth > 0.0]
  assert positive.numel() > raw_depth.numel() * 0.8
  assert float(positive.min()) > 0.10
  assert float((raw_depth > 0.40).float().mean()) > 0.80
  assert float(raw_depth[:, :24].median()) > float(raw_depth[:, 24:].median())

  # Verify 20 Hz depth cadence over 10 control steps (50 Hz -> refreshes at steps 3, 5, 8, 10).
  obs_term = None
  for term_cfg in env.observation_manager._group_obs_class_term_cfgs["depth"]:
    obs_term = term_cfg.func
  assert obs_term is not None
  initial_refreshes = obs_term.refresh_count

  actions = torch.zeros(4, len(LOWER_BODY_JOINT_NAMES), device="cuda:0")
  refresh_counts = []
  for _ in range(10):
    env.step(actions)
    refresh_counts.append(obs_term.refresh_count - initial_refreshes)

  # 10 steps * 0.02 s = 0.20 s at 20 Hz -> exactly 4 periodic refreshes.
  assert refresh_counts[-1] == 4
  # Should not refresh on step 1 (0.02 s < 0.05 s).
  assert refresh_counts[0] == 0
  env.close()
