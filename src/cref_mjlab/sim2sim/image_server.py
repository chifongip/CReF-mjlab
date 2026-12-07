"""MuJoCo offscreen depth camera renderer and POSIX shared-memory publisher for CReF."""

from __future__ import annotations

import logging
import time
from collections import deque
from multiprocessing import shared_memory
from threading import Event

import numpy as np

from cref_mjlab.sim2sim.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


class MujocoCamera:
  """Offscreen depth renderer converting MuJoCo z-buffer depth into linear meters."""

  def __init__(self, mj_model, mj_data, cam_id: int, img_shape: list[int] | tuple[int, int]):
    self.mj_model = mj_model
    self.mj_data = mj_data
    self.img_shape = tuple(img_shape)
    self.cam_id = cam_id
    if cam_id == -1:
      raise ValueError("Camera not found in the model.")
    # Created lazily on the rendering thread so EGL binds to the worker thread.
    self.cam_renderer = None

  def _ensure_renderer(self) -> None:
    if self.cam_renderer is None:
      from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

      self.cam_renderer = MujocoRenderer(
        self.mj_model,
        self.mj_data,
        camera_id=self.cam_id,
        width=self.img_shape[1],
        height=self.img_shape[0],
      )

  def get_frame(self) -> np.ndarray:
    self._ensure_renderer()
    assert self.cam_renderer is not None
    return self._depth_2_meters(self.cam_renderer.render("depth_array"))

  def _depth_2_meters(self, depth: np.ndarray) -> np.ndarray:
    extend = self.mj_model.stat.extent
    near = self.mj_model.vis.map.znear * extend
    far = self.mj_model.vis.map.zfar * extend
    return near / (1.0 - depth * (1.0 - near / far))

  def release(self) -> None:
    if self.cam_renderer is not None:
      self.cam_renderer.close()
      self.cam_renderer = None


class ImageServer:
  """Publishes CReF-normalized ``[N, 1, H, W]`` float32 depth frames into shared memory."""

  def __init__(self, config: dict, img_shm_name: str):
    self.near_clip = float(config.get("near_clip", 0.1))
    self.far_clip = float(config.get("far_clip", 3.0))
    self.if_resize = bool(config.get("if_resize", False))
    self.expected_shape = (
      config.get("resized_image_shape", [48, 64])
      if self.if_resize
      else config.get("image_shape", [48, 64])
    )
    self.depth_delay = int(config.get("depth_delay", 0))
    self.depth_buffer: deque[np.ndarray] = deque(maxlen=self.depth_delay + 1)

    self.cameras: list[MujocoCamera] = []
    self.camera_names: list[str] = []
    image_shape = config.get("image_shape", [48, 64])
    fps = float(config.get("fps", 20))
    for camera_name, cam_id in config["id_numbers"].items():
      logger.info(f"[Image Server] Initializing {camera_name}: shape={image_shape}, id={cam_id}")
      self.cameras.append(MujocoCamera(config["mj_model"], config["mj_data"], cam_id, image_shape))
      self.camera_names.append(camera_name)
    if not self.cameras:
      raise ValueError("No valid cameras found")

    expected_shape = [len(self.cameras), 1, int(self.expected_shape[0]), int(self.expected_shape[1])]
    memory_size = int(np.prod(expected_shape)) * np.dtype(np.float32).itemsize
    try:
      self.image_shm = shared_memory.SharedMemory(create=True, size=memory_size, name=img_shm_name)
      self._owns_shm = True
      logger.info(f"[Image Server] Created shared memory: {img_shm_name}")
    except FileExistsError:
      self.image_shm = shared_memory.SharedMemory(name=img_shm_name)
      self._owns_shm = False
      logger.info(f"[Image Server] Connected to existing shared memory: {img_shm_name}")
    self.img_array = np.ndarray(expected_shape, dtype=np.float32, buffer=self.image_shm.buf)
    self.img_array.fill(0.5)  # Normalized value for d_max / d_max - 0.5 = 0.5.
    logger.info(
      f"[Image Server] Shared memory: shape={expected_shape}, dtype=float32, delay={self.depth_delay}"
    )

    self.rate = RateLimiter(fps)
    self._stop = Event()
    self._closed = False
    self.frame_count = 0
    self.frame_times: deque[float] = deque()

  def _post_process_frame(self, frame: np.ndarray) -> np.ndarray:
    """Apply CReF depth normalization: misses->far_clip, clip[near, far], raw/far - 0.5."""
    if self.if_resize:
      import cv2

      frame = cv2.resize(
        frame,
        (int(self.expected_shape[1]), int(self.expected_shape[0])),
        interpolation=cv2.INTER_CUBIC,
      )
    depth = np.asarray(frame, dtype=np.float32)
    depth = np.where((~np.isfinite(depth)) | (depth <= 0.0), self.far_clip, depth)
    depth = np.clip(depth, self.near_clip, self.far_clip)
    return (depth / self.far_clip - 0.5).astype(np.float32, copy=False)

  def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    for camera in self.cameras:
      camera.release()
    self.image_shm.close()
    if self._owns_shm:
      try:
        self.image_shm.unlink()
      except FileNotFoundError:
        pass
    logger.info("[Image Server] Closed.")

  def stop(self) -> None:
    self._stop.set()

  def send_process(self) -> None:
    try:
      while not self._stop.is_set():
        frames = []
        for camera in self.cameras:
          frame = camera.get_frame()
          if frame is None:
            break
          frame = self._post_process_frame(frame)
          frames.append(frame[None])  # [H, W] -> [C=1, H, W]
        if len(frames) != len(self.cameras):
          continue
        full_image = np.stack(frames, axis=0)  # Always [N, 1, H, W]

        if self.depth_delay > 0:
          self.depth_buffer.append(full_image.copy())
          if len(self.depth_buffer) > self.depth_delay:
            full_image = self.depth_buffer[-(self.depth_delay + 1)]
          else:
            full_image = self.depth_buffer[0]

        np.copyto(self.img_array, full_image.astype(np.float32, copy=False))

        current_time = time.time()
        self.frame_times.append(current_time)
        while self.frame_times and self.frame_times[0] < current_time - 1.0:
          self.frame_times.popleft()
        self.frame_count += 1
        if self.frame_count % 60 == 0:
          logger.info(f"[Image Server] FPS: {len(self.frame_times):.2f}, Frames: {self.frame_count}")
        self.rate.sleep()
    except KeyboardInterrupt:
      logger.info("[Image Server] Interrupted by user.")
    finally:
      self.close()
