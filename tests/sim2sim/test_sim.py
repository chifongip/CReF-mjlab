"""Tests for the CReF-mjlab MuJoCo sim2sim scene, camera, terrains, and depth publisher."""

from __future__ import annotations

import json
from multiprocessing import shared_memory
from uuid import uuid4

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("yaml")

from cref_mjlab.assets import ASSET_ROOT  # noqa: E402
from cref_mjlab.sim2sim.run_sim import load_config  # noqa: E402


@pytest.fixture(scope="module")
def config():
  return load_config()


@pytest.fixture(scope="module")
def model(config):
  return mujoco.MjModel.from_xml_path(config["ROBOT_SCENE"])


def test_scene_matches_cref_g1_model(model, config):
  g1 = json.loads((ASSET_ROOT / "robots" / "g1" / "g1_model.json").read_text())
  robot = config["ROBOT_CFG"]
  assert not robot["FREE_BASE"] and model.nu == robot["NUM_MOTORS"] == 29
  assert (model.nq, model.nv) == (36, 35)
  assert model.opt.iterations == 50

  # Joint order and armatures match g1_model.json.
  joint_names = [model.joint(i).name for i in range(1, model.njnt)]
  assert joint_names == g1["joint_names"]
  np.testing.assert_allclose(model.dof_armature[6:], g1["joint_armature"], atol=1e-6)

  # All 14 foot sole capsules (7 per foot) and 19 body/limb collision geoms exist in group 3.
  foot_geoms = [
    f"{side}_foot{idx}_collision" for side in ("left", "right") for idx in range(1, 8)
  ]
  for name in foot_geoms:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"Missing training foot sole capsule '{name}'"
    assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert model.geom_group[gid] == 3
    assert model.geom_condim[gid] == 3
    assert model.geom_priority[gid] == 1
    assert model.geom_size[gid, 0] == pytest.approx(0.01)
    np.testing.assert_allclose(model.geom_friction[gid], (0.6, 0.005, 0.0001), atol=1e-6)

  group3_geoms = [gid for gid in range(model.ngeom) if model.geom_group[gid] == 3]
  assert len(group3_geoms) == 33
  assert model.nexclude == 4
  assert model.nsite == 0

  # Single front depth camera matching CReF Sec. III.A (50 deg downward pitch, fovy 69 deg).
  poses = list(robot["cameras"]["poses"])
  assert poses == ["cam_front_depth"]
  cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_front_depth")
  assert cam_id >= 0
  assert model.cam_fovy[cam_id] == pytest.approx(69.0)
  np.testing.assert_allclose(model.cam_pos[cam_id], (0.15, 0.06, 0.02), atol=1e-6)
  np.testing.assert_allclose(
    model.cam_quat[cam_id], (0.664463, 0.241845, -0.241845, -0.664463), atol=1e-5
  )

  # Actuator limits match g1_model.json and YAML config.
  np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], robot["motor_effort_limit_list"])
  np.testing.assert_allclose(model.actuator_ctrlrange[:, 1], g1["effort_limits_nm"])


def test_sim2sim_robot_matches_training_build_g1_spec(model):
  pytest.importorskip("scipy")
  from cref_mjlab.robots.g1 import build_g1_spec

  train_model = build_g1_spec().compile()
  assert model.nbody == train_model.nbody
  np.testing.assert_allclose(model.body_mass, train_model.body_mass, rtol=1e-5, atol=1e-6)
  assert model.nexclude == train_model.nexclude


def test_scene_terrains_straight_line_and_flat_spawn(model):
  # Robot spawns on flat ground at (0, 0, 0.80) facing +X.
  pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  np.testing.assert_allclose(model.body_pos[pelvis_id], (0.0, 0.0, 0.8), atol=1e-5)

  # Four terrain types arranged sequentially in a straight line along Y = 0.0:
  # 1) Ascending stairs -> 2) Gaps -> 3) Descending stairs -> 4) Raised platforms.
  ordered_sections = [
    ("stairs_up_1", 0.15),
    ("stairs_up_2", 0.30),
    ("stairs_up_3", 0.45),
    ("stairs_up_4", 0.60),
    ("stairs_up_landing", 0.75),
    ("gap_bridge_1", 0.75),
    ("gap_landing", 0.75),
    ("stairs_down_1", 0.60),
    ("stairs_down_2", 0.45),
    ("stairs_down_3", 0.30),
    ("stairs_down_4", 0.15),
    ("platform_med", 0.25),
    ("platform_hard", 0.35),
  ]
  prev_x = 0.0
  for name, top_z in ordered_sections:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"Missing terrain geom '{name}'"
    assert model.geom_pos[gid, 1] == pytest.approx(0.0, abs=1e-5)
    assert model.geom_pos[gid, 0] > prev_x
    assert model.geom_pos[gid, 2] + model.geom_size[gid, 2] == pytest.approx(top_z, abs=1e-5)
    prev_x = float(model.geom_pos[gid, 0])

  # Verify the two gaps between stairs_up_landing -> gap_bridge_1 -> gap_landing.
  def _x_bounds(geom_name: str) -> tuple[float, float]:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    return (
      float(model.geom_pos[gid, 0] - model.geom_size[gid, 0]),
      float(model.geom_pos[gid, 0] + model.geom_size[gid, 0]),
    )

  assert _x_bounds("gap_bridge_1")[0] - _x_bounds("stairs_up_landing")[1] == pytest.approx(0.35)
  assert _x_bounds("gap_landing")[0] - _x_bounds("gap_bridge_1")[1] == pytest.approx(0.50)

  # No rotated slope box remains in the world, and terrain boxes use zero contact margin.
  for gid in range(model.ngeom):
    if model.geom_bodyid[gid] == 0 and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
      np.testing.assert_allclose(model.geom_quat[gid], (1.0, 0.0, 0.0, 0.0), atol=1e-5)
      assert model.geom_margin[gid] == pytest.approx(0.0)


def test_depth_settings_match_cref_training(config):
  props = config["ROBOT_CFG"]["cameras"]["props"]
  assert (props["width"], props["height"], props["resized_width"], props["resized_height"]) == (
    64,
    48,
    64,
    48,
  )
  assert props["if_resize"] is False
  assert (props["near_clip"], props["far_clip"], props["frame_rate"], props["depth_delay"]) == (
    0.1,
    3.0,
    20,
    0,
  )
  assert config["SIMULATE_DT"] == 0.005 and config["VIEWER_DT"] == 0.02


def test_image_server_post_process_matches_cref_formula():
  from cref_mjlab.sim2sim.image_server import ImageServer

  server = ImageServer.__new__(ImageServer)
  server.if_resize = False
  server.expected_shape = [48, 64]
  server.near_clip = 0.1
  server.far_clip = 3.0

  rng = np.random.default_rng(0)
  depth = rng.uniform(-0.2, 4.5, size=(48, 64)).astype(np.float32)
  depth[0, 0] = 0.0
  depth[0, 1] = np.nan

  actual = server._post_process_frame(depth)
  expected = np.where((~np.isfinite(depth)) | (depth <= 0.0), 3.0, depth)
  expected = np.clip(expected, 0.1, 3.0) / 3.0 - 0.5
  np.testing.assert_allclose(actual, expected, atol=1e-6)
  assert actual[0, 0] == pytest.approx(0.5)
  assert actual[0, 1] == pytest.approx(0.5)


def test_stopped_image_server_unlinks_shared_memory(model):
  from cref_mjlab.sim2sim.image_server import ImageServer

  name = f"cref_sim2sim_test_{uuid4().hex}"
  server = ImageServer(
    {
      "mj_model": model,
      "mj_data": mujoco.MjData(model),
      "image_shape": [48, 64],
      "id_numbers": {"cam_front_depth": model.camera("cam_front_depth").id},
    },
    name,
  )
  assert server.img_array.shape == (1, 1, 48, 64)
  server.stop()
  server.send_process()
  server.close()  # idempotent
  with pytest.raises(FileNotFoundError):
    shared_memory.SharedMemory(name=name)


def test_load_config_resolves_relative_and_absolute_scenes(tmp_path):
  rel_cfg = tmp_path / "rel.yaml"
  rel_cfg.write_text("ROBOT_SCENE: scene.xml\n")
  assert load_config(str(rel_cfg))["ROBOT_SCENE"] == str((tmp_path / "scene.xml").resolve())

  abs_scene = (tmp_path / "other" / "scene.xml").resolve()
  abs_cfg = tmp_path / "abs.yaml"
  abs_cfg.write_text(f"ROBOT_SCENE: {abs_scene}\n")
  assert load_config(abs_cfg)["ROBOT_SCENE"] == str(abs_scene)


def test_depth_overlay_rgb_shape_and_range():
  pytest.importorskip("unitree_sdk2py")
  from cref_mjlab.sim2sim.simulator import depth_to_overlay_rgb

  frame = np.full((48, 64), -0.5, dtype=np.float32)
  frame[10:20, 10:20] = 0.5
  rgb = depth_to_overlay_rgb(frame, scale=4)
  assert rgb.shape == (192, 256, 3) and rgb.dtype == np.uint8
  assert (rgb[1, 1] == 0).all()
  assert (rgb[45, 45] == 255).all()
  assert (rgb[0, 0] == 200).all()

  rgb_with_vel = depth_to_overlay_rgb(frame, scale=4, velocities=(0.65, -0.05, 0.25))
  assert rgb_with_vel.shape == (192 + 80, 256, 3) and rgb_with_vel.dtype == np.uint8
  # Text pixels rendered inside the footer (brighter than dark background).
  assert rgb_with_vel[194:-1, 1:-1].max() > 150


def test_camera_frustum_matches_training_pose_and_fov(model):
  pytest.importorskip("unitree_sdk2py")
  from cref_mjlab.sim2sim.simulator import add_camera_frustum_to_scene

  data = mujoco.MjData(model)
  g1 = json.loads((ASSET_ROOT / "robots" / "g1" / "g1_model.json").read_text())
  data.qpos[7:] = np.asarray(g1["standing_joint_position_rad"], dtype=np.float64)
  mujoco.mj_forward(model, data)

  cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam_front_depth")
  torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
  expected_pos = data.xpos[torso_id] + data.xmat[torso_id].reshape(3, 3) @ np.array(
    (0.15, 0.06, 0.02), dtype=np.float64
  )
  np.testing.assert_allclose(data.cam_xpos[cam_id], expected_pos, atol=1e-6)

  scene = mujoco.MjvScene(model, maxgeom=64)
  frustum_depth = 0.25
  aspect = 64.0 / 48.0
  add_camera_frustum_to_scene(
    scene, model, data, "cam_front_depth", aspect=aspect, frustum_depth=frustum_depth
  )
  # 4 corner rays + 4 far edges + 1 optical axis = 9 lines.
  assert scene.ngeom == 9
  for i in range(9):
    assert scene.geoms[i].type == mujoco.mjtGeom.mjGEOM_LINE

  # Optical axis is the 9th geom: apex at cam_xpos and 50 deg downward pitch along +X.
  axis_geom = scene.geoms[8]
  np.testing.assert_allclose(axis_geom.pos, data.cam_xpos[cam_id], atol=1e-5)
  assert axis_geom.size[2] == pytest.approx(frustum_depth, abs=1e-5)
  expected_axis = np.array([np.cos(np.radians(50.0)), 0.0, -np.sin(np.radians(50.0))])
  np.testing.assert_allclose(axis_geom.mat[:, 2], expected_axis, atol=1e-4)

  # Corner ray subtends half-diagonal matching fovy=69 deg and aspect=64/48.
  corner_geom = scene.geoms[0]
  np.testing.assert_allclose(corner_geom.pos, data.cam_xpos[cam_id], atol=1e-5)
  half_h = frustum_depth * np.tan(np.radians(69.0) * 0.5)
  half_w = half_h * aspect
  expected_len = float(np.sqrt(frustum_depth**2 + half_w**2 + half_h**2))
  assert corner_geom.size[2] == pytest.approx(expected_len, abs=1e-5)

  # Capacity guard and unknown camera guard do not overflow or crash.
  small_scene = mujoco.MjvScene(model, maxgeom=5)
  add_camera_frustum_to_scene(small_scene, model, data, "cam_front_depth")
  assert small_scene.ngeom == 0
  add_camera_frustum_to_scene(scene, model, data, "missing_camera")
  assert scene.ngeom == 9
