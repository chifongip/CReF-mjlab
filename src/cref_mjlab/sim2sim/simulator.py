"""MuJoCo sim2sim simulator loop, passive viewer, follow-camera video recorder, and depth server."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from threading import Thread

import mujoco
import mujoco.viewer
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from cref_mjlab.assets import ASSET_ROOT
from cref_mjlab.sim2sim.bridge import ElasticBand, UnitreeSdk2Bridge
from cref_mjlab.sim2sim.image_server import ImageServer
from cref_mjlab.sim2sim.policy import unpack_cmd_vel
from cref_mjlab.sim2sim.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


def depth_to_overlay_rgb(
  depth_norm: np.ndarray,
  scale: int = 4,
  velocities: tuple[float, float, float] | None = None,
) -> np.ndarray:
  """Convert a normalized CReF depth frame ``[H, W]`` in ``[-0.5, 0.5]`` to an RGB uint8 overlay.

  When ``velocities = (v_x, v_y, v_yaw)`` is provided, appends a dark telemetry footer
  directly below the depth image.
  """
  gray = np.round(np.clip(np.asarray(depth_norm, dtype=np.float32) + 0.5, 0.0, 1.0) * 255.0).astype(
    np.uint8
  )
  if scale > 1:
    gray = np.repeat(np.repeat(gray, scale, axis=0), scale, axis=1)
  rgb = np.repeat(gray[:, :, None], 3, axis=2)

  if velocities is not None:
    import cv2

    vx, vy, vyaw = velocities
    footer_h = 80
    footer = np.full((footer_h, rgb.shape[1], 3), (24, 28, 34), dtype=np.uint8)
    cv2.putText(
      footer,
      "Command Velocity",
      (10, 18),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.48,
      (150, 210, 255),
      1,
      cv2.LINE_AA,
    )
    lines = (
      f"v_x  : {vx:+.2f} m/s",
      f"v_y  : {vy:+.2f} m/s",
      f"v_yaw: {vyaw:+.2f} rad/s",
    )
    for idx, text in enumerate(lines):
      cv2.putText(
        footer,
        text,
        (10, 38 + idx * 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
      )
    # 1-px separator between depth image and velocity footer.
    footer[0, :, :] = 140
    rgb = np.concatenate((rgb, footer), axis=0)

  # 1-px light border so the overlay stays legible against dark backgrounds.
  rgb[0, :, :] = 200
  rgb[-1, :, :] = 200
  rgb[:, 0, :] = 200
  rgb[:, -1, :] = 200
  return rgb


_IDENTITY_MAT = np.eye(3, dtype=np.float64).ravel()
_ZEROS_3 = np.zeros(3, dtype=np.float64)


def _add_scene_line(
  scene: mujoco.MjvScene,
  p1: np.ndarray,
  p2: np.ndarray,
  width: float,
  rgba: tuple[float, float, float, float],
) -> None:
  """Append a single wireframe line geom to ``scene`` if capacity allows."""
  if scene.ngeom >= scene.maxgeom:
    return
  geom = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    geom,
    mujoco.mjtGeom.mjGEOM_LINE,
    _ZEROS_3,
    _ZEROS_3,
    _IDENTITY_MAT,
    np.asarray(rgba, dtype=np.float32),
  )
  mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, p1, p2)
  scene.ngeom += 1


def add_camera_frustum_to_scene(
  scene: mujoco.MjvScene,
  mj_model: mujoco.MjModel,
  mj_data: mujoco.MjData,
  camera_name: str,
  aspect: float = 64.0 / 48.0,
  frustum_depth: float = 0.25,
) -> None:
  """Draw the exact FOV frustum and optical axis of ``camera_name`` into ``scene``.

  Reads ``mj_data.cam_xpos`` / ``cam_xmat`` and ``mj_model.cam_fovy`` directly so the
  visualized position and orientation stay 1-to-1 with MuJoCo's depth camera.
  """
  cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
  if cam_id < 0 or scene.ngeom + 9 > scene.maxgeom:
    return

  cpos = mj_data.cam_xpos[cam_id]
  cmat = mj_data.cam_xmat[cam_id].reshape(3, 3)
  half_h = frustum_depth * math.tan(math.radians(float(mj_model.cam_fovy[cam_id])) * 0.5)
  half_w = half_h * aspect
  corners = [
    cpos + cmat @ np.array((sx * half_w, sy * half_h, -frustum_depth), dtype=np.float64)
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
  ]

  frustum_rgba = (0.2, 0.95, 0.35, 0.85)
  for idx in range(4):
    _add_scene_line(scene, cpos, corners[idx], 2.0, frustum_rgba)
    _add_scene_line(scene, corners[idx], corners[(idx + 1) % 4], 2.0, frustum_rgba)

  axis_end = cpos + cmat @ np.array((0.0, 0.0, -frustum_depth), dtype=np.float64)
  _add_scene_line(scene, cpos, axis_end, 2.5, (1.0, 0.35, 0.25, 0.9))


class CReFSim2SimSimulator:
  """Runs 200 Hz MuJoCo physics with DDS bridge, elastic band, viewer, and 20 Hz depth server."""

  def __init__(self, config: dict, video_path: str = "logs/sim2sim/simulation.mp4"):
    self.config = config
    self.video_path = video_path
    self.init_config()
    self.init_scene()
    self.init_factory()
    self.init_robot_bridge()

    self.sim_thread = Thread(target=self.simulation_thread)
    self.record_thread = None
    if self.config.get("USE_RENDERER", False):
      self.record_thread = Thread(
        target=self.record_video, args=(self.video_path,), daemon=True
      )
    self.init_cams()

  def init_config(self) -> None:
    self.robot_config = self.config["ROBOT_CFG"]
    self.num_dof = self.robot_config["NUM_JOINTS"]
    self.num_motor = self.robot_config["NUM_MOTORS"]
    self.sim_dt = float(self.config["SIMULATE_DT"])
    self.viewer_dt = float(self.config["VIEWER_DT"])
    self.torques = np.zeros(self.num_motor, dtype=np.float64)
    self.logger = logger
    self.rate = RateLimiter(1.0 / self.sim_dt)

  def _prime_offscreen_gl(self) -> None:
    """Create an EGL offscreen context before launching the GLFW passive viewer."""
    if os.environ.get("MUJOCO_GL", "").lower() != "egl":
      return
    if not (
      self.config.get("USE_RENDERER", False)
      or self.config.get("USE_CAMERA", False)
      or bool(self.robot_config.get("cameras"))
    ):
      return
    try:
      self._gl_prime_renderer = mujoco.Renderer(self.mj_model, height=64, width=64)
      self._gl_prime_renderer.update_scene(self.mj_data)
      self._gl_prime_renderer.render()
      self.logger.info("Primed EGL offscreen context before viewer launch.")
    except Exception as exc:
      self.logger.warning(f"Failed to prime EGL context: {exc}")

  def init_scene(self) -> None:
    self.logger.info(f"Loading scene: {self.config['ROBOT_SCENE']}")
    self.mj_model = mujoco.MjModel.from_xml_path(self.config["ROBOT_SCENE"])
    self.mj_data = mujoco.MjData(self.mj_model)
    self.mj_model.opt.timestep = self.sim_dt
    g1 = json.loads((ASSET_ROOT / "robots" / "g1" / "g1_model.json").read_text())
    self.mj_data.qpos[7:] = np.asarray(g1["standing_joint_position_rad"], dtype=np.float64)
    mujoco.mj_forward(self.mj_model, self.mj_data)
    self._prime_offscreen_gl()
    self.elastic_band = ElasticBand()
    if self.config["ENABLE_ELASTIC_BAND"]:
      self.band_attached_link = self.mj_model.body(
        self.config.get("BAND_ATTACHED_LINK", "torso_link")
      ).id
      self.viewer = mujoco.viewer.launch_passive(
        self.mj_model,
        self.mj_data,
        key_callback=self.elastic_band.MujuocoKeyCallback,
        show_left_ui=False,
        show_right_ui=False,
      )
    else:
      self.viewer = mujoco.viewer.launch_passive(
        self.mj_model,
        self.mj_data,
        show_left_ui=False,
        show_right_ui=False,
      )
    self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True
    self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = bool(
      self.config.get("SHOW_CAMERA_VIZ", True)
    )
    if self.config.get("SHOW_DEPTH_OVERLAY", True):
      # Force mjr_overlay to run before mjr_drawPixels so 2D GL state is reset even when
      # both left and right toolbars are hidden.
      self.viewer.set_texts(
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, " ", "")
      )

  def init_factory(self) -> None:
    interface = self.config.get("INTERFACE")
    if interface:
      ChannelFactoryInitialize(self.config["DOMAIN_ID"], interface)
    else:
      ChannelFactoryInitialize(self.config["DOMAIN_ID"])

  def init_robot_bridge(self) -> None:
    self.robot_bridge = UnitreeSdk2Bridge(self.mj_model, self.mj_data, self.robot_config)
    if self.config["USE_JOYSTICK"]:
      self.robot_bridge.SetupJoystick(
        device_id=self.config["JOYSTICK_DEVICE"], js_type=self.config["JOYSTICK_TYPE"]
      )

  def compute_torques(self) -> None:
    if self.robot_bridge.low_cmd:
      motor_cmd = self.robot_bridge.low_cmd.motor_cmd
      for i in range(self.robot_bridge.num_motor):
        m = motor_cmd[i]
        self.torques[i] = (
          m.tau
          + m.kp * (m.q - self.mj_data.qpos[7 + i])
          + m.kd * (m.dq - self.mj_data.qvel[6 + i])
        )
    self.torques = np.clip(
      self.torques, -self.robot_bridge.torque_limit, self.robot_bridge.torque_limit
    )

  def sim_step(self) -> None:
    self.robot_bridge.PublishLowState()
    if self.robot_bridge.joystick:
      self.robot_bridge.PublishWirelessController()
    if self.config["ENABLE_ELASTIC_BAND"] and self.elastic_band.enable:
      self.mj_data.xfrc_applied[self.band_attached_link, :3] = self.elastic_band.Advance(
        self.mj_data.qpos[:3], self.mj_data.qvel[:3]
      )
    elif self.config["ENABLE_ELASTIC_BAND"]:
      self.mj_data.xfrc_applied[self.band_attached_link, :3] = 0.0
    self.compute_torques()
    if self.robot_bridge.free_base:
      self.mj_data.ctrl = np.concatenate((np.zeros(6), self.torques))
    else:
      self.mj_data.ctrl = self.torques
    mujoco.mj_step(self.mj_model, self.mj_data)

  def _camera_aspect_ratio(self) -> float:
    props = self.robot_config.get("cameras", {}).get("props", {})
    if props.get("if_resize", False):
      w = float(props.get("resized_width", 64))
      h = float(props.get("resized_height", 48))
    else:
      w = float(props.get("width", 64))
      h = float(props.get("height", 48))
    return w / h if h > 0 else 64.0 / 48.0

  def _update_camera_viz(self) -> None:
    if not self.config.get("SHOW_CAMERA_VIZ", True):
      return
    user_scn = getattr(self.viewer, "user_scn", None)
    if user_scn is None:
      return
    aspect = self._camera_aspect_ratio()
    camera_names = tuple(self.robot_config.get("cameras", {}).get("poses", ()))
    with self.viewer.lock():
      user_scn.ngeom = 0
      for camera_name in camera_names:
        add_camera_frustum_to_scene(
          user_scn, self.mj_model, self.mj_data, camera_name, aspect=aspect
        )

  def _update_depth_overlay(self) -> None:
    if not self.config.get("SHOW_DEPTH_OVERLAY", True):
      return
    vp = self.viewer.viewport
    if vp.width <= 0 or vp.height <= 0:
      return
    reserve = self.robot_bridge.low_cmd.reserve if self.robot_bridge.low_cmd else None
    cmd_vel = unpack_cmd_vel(reserve)
    rgb = depth_to_overlay_rgb(self.server.img_array[0, 0], scale=4, velocities=cmd_vel)
    h, w = rgb.shape[:2]
    margin = 12
    if vp.width < w + margin or vp.height < h + margin:
      return
    rect = mujoco.MjrRect(
      left=vp.left + vp.width - w - margin,
      bottom=vp.bottom + vp.height - h - margin,
      width=w,
      height=h,
    )
    self.viewer.set_images((rect, rgb))

  def simulation_thread(self) -> None:
    sim_cnt = 0
    viewer_decimation = max(1, round(self.viewer_dt / self.sim_dt))
    start_time = time.time()
    while self.viewer.is_running():
      self.sim_step()
      if sim_cnt % viewer_decimation == 0:
        self._update_camera_viz()
        self._update_depth_overlay()
        self.viewer.sync()
      sim_cnt += 1
      if sim_cnt % 1000 == 0:
        end_time = time.time()
        self.logger.info(f"FPS: {1000 / (end_time - start_time):.2f}")
        start_time = end_time
      self.rate.sleep()

  def record_video(self, filename: str = "logs/sim2sim/simulation.mp4") -> None:
    """Follow camera on torso_link at VIEWER_DT; lazily opens video when ``R`` toggle is active."""
    from pathlib import Path

    import imageio

    fps = int(1.0 / self.viewer_dt)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    show_camera_viz = bool(self.config.get("SHOW_CAMERA_VIZ", True))
    scene_opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(scene_opt)
    scene_opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = show_camera_viz
    aspect = self._camera_aspect_ratio()
    camera_names = tuple(self.robot_config.get("cameras", {}).get("poses", ()))
    root_id = self.mj_model.body("torso_link").id
    video = None
    self.logger.info("Video recording thread started (press R in viewer to record).")
    try:
      with mujoco.Renderer(self.mj_model, height=480, width=640) as renderer:
        while self.viewer.is_running():
          if getattr(self.elastic_band, "video_recording", False):
            if video is None:
              Path(filename).parent.mkdir(parents=True, exist_ok=True)
              video = imageio.get_writer(filename, fps=fps)
            cam.lookat[:] = self.mj_data.xpos[root_id].copy()
            cam.distance = 3.0
            cam.azimuth = 90.0
            cam.elevation = -20.0
            renderer.update_scene(self.mj_data, camera=cam, scene_option=scene_opt)
            if show_camera_viz:
              for camera_name in camera_names:
                add_camera_frustum_to_scene(
                  renderer.scene, self.mj_model, self.mj_data, camera_name, aspect=aspect
                )
            video.append_data(renderer.render())
          time.sleep(self.viewer_dt)
    finally:
      if video is not None:
        video.close()
        self.logger.info(f"Video saved to {filename}")

  def init_cams(self) -> None:
    camera_config = self.robot_config["cameras"]
    props = camera_config["props"]
    image_config = {
      "mj_model": self.mj_model,
      "mj_data": self.mj_data,
      "fps": props["frame_rate"],
      "image_shape": [props["height"], props["width"]],
      "if_resize": props["if_resize"],
      "resized_image_shape": [props["resized_height"], props["resized_width"]],
      "near_clip": props["near_clip"],
      "far_clip": props["far_clip"],
      "depth_delay": props.get("depth_delay", 0),
      "id_numbers": {},
    }
    for camera_name in camera_config["poses"]:
      cam_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
      self.logger.info(f"Camera '{camera_name}' ID: {cam_id}")
      image_config["id_numbers"][camera_name] = cam_id
    self.server = ImageServer(
      image_config, img_shm_name=self.config.get("IMG_SHM_NAME", "depth_img_shm")
    )
    self.cam_thread = Thread(target=self.server.send_process, daemon=True)
