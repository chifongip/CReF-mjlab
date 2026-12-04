"""Official mjlab CameraSensor wrapper enforcing CReF's 20 Hz depth stream."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import CameraSensor, CameraSensorCfg

from cref_mjlab.robots.g1 import (
  CAM_FRONT_DEPTH_FOVY,
  CAM_FRONT_DEPTH_POS,
  CAM_FRONT_DEPTH_QUAT,
)
from cref_mjlab.sensors.lazy_raycast import LazyRayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.observation_manager import ObservationTermCfg


def make_front_depth_camera_cfg(
  name: str = "cam_front_depth",
  width: int = 64,
  height: int = 48,
  enabled_geom_groups: tuple[int, ...] = (0, 3),
) -> CameraSensorCfg:
  """Create waist-mounted cam_front_depth CameraSensorCfg (64x48 planar depth)."""
  return CameraSensorCfg(
    name=name,
    parent_body="robot/torso_link",
    pos=CAM_FRONT_DEPTH_POS,
    quat=CAM_FRONT_DEPTH_QUAT,
    fovy=CAM_FRONT_DEPTH_FOVY,
    width=width,
    height=height,
    data_types=("depth",),
    use_textures=False,
    use_shadows=False,
    enabled_geom_groups=enabled_geom_groups,
  )


def normalize_depth_tensor(
  raw_depth: torch.Tensor,
  near_clip: float = 0.1,
  d_max: float = 3.0,
  out: torch.Tensor | None = None,
) -> torch.Tensor:
  """Convert raw mujoco_warp depth [B, H, W, 1] to CReF normalized [B, 1, H, W].

  mujoco_warp writes 0.0 for background/miss rays beyond zfar or sky; those are
  remapped to d_max before clamping to [near_clip, d_max] and applying
  D_t = D_raw / d_max - 0.5 (Section II.B.1).
  """
  if raw_depth.ndim != 4 or raw_depth.shape[-1] != 1:
    raise ValueError(f"Expected raw_depth shape [B, H, W, 1], got {tuple(raw_depth.shape)}")
  depth = torch.where(raw_depth <= 0.0, d_max, raw_depth)
  depth.clamp_(min=near_clip, max=d_max).div_(d_max).sub_(0.5)
  permuted = depth.permute(0, 3, 1, 2)
  if out is not None:
    out.copy_(permuted)
    return out
  return permuted.contiguous()


class DepthObservationTerm(ManagerTermBase):
  """20 Hz sample-and-hold depth observation term (Section II.B.1 & II.D).

  Maintains ping-pong double buffers so zero-copy training consumers (such as
  ``rsl_rl``'s ``act -> step -> add_transition`` loop) never observe an in-place
  overwrite of the previous step's depth tensor. With ``sync_phase=True`` (default),
  the periodic 20 Hz camera clock stays globally synchronized across environments
  while freshly reset environments still receive an immediate depth refresh, enabling
  true 20 Hz selective camera rendering and zero-pixel-diff rollout caching.
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "cam_front_depth"))
    self.update_hz: float = float(params.get("update_hz", 20.0))
    self.update_dt: float = 1.0 / self.update_hz
    self.near_clip: float = float(params.get("near_clip", 0.1))
    self.d_max: float = float(params.get("d_max", 3.0))
    self.sync_phase: bool = bool(params.get("sync_phase", True))

    # Ensure any LazyRayCastSensor in the scene is bound to the shared SensorContext.
    scene_ctx = getattr(env.scene, "sensor_context", None)
    if scene_ctx is not None:
      for sns in env.scene.sensors.values():
        if isinstance(sns, LazyRayCastSensor) and sns._ctx is None:
          sns.set_context(scene_ctx)

    sensor: CameraSensor = env.scene[self.sensor_name]
    h, w = sensor.cfg.height, sensor.cfg.width
    default_val = 0.5  # Normalized value corresponding to d_max / d_max - 0.5 = 0.5.
    self._buffers = (
      torch.full((self.num_envs, 1, h, w), default_val, device=self.device, dtype=torch.float32),
      torch.full((self.num_envs, 1, h, w), default_val, device=self.device, dtype=torch.float32),
    )
    self._active_buf: int = 0
    self._cached_depth: torch.Tensor = self._buffers[0]

    self._elapsed_s = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
    self._needs_refresh = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
    self._global_elapsed_s: float = 0.0
    self._needs_full_refresh: bool = True
    self._pending_reset_ids: torch.Tensor | None = None
    self._last_step_counter: int = -1
    self.refresh_count: int = 0

    # Last-step refresh metadata consumed by CReFPPO for zero-pixel-diff caching & dedup.
    self._last_refresh_mode: Literal["all", "none", "partial"] = "all"
    self._last_refresh_ids: torch.Tensor | None = None
    self._last_returned_ptr: int = self._cached_depth.data_ptr()

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    is_full = (
      env_ids is None
      or isinstance(env_ids, slice)
      or (isinstance(env_ids, torch.Tensor) and env_ids.numel() == self.num_envs)
    )
    if is_full:
      self._elapsed_s.zero_()
      self._needs_refresh.fill_(True)
      self._global_elapsed_s = 0.0
      self._needs_full_refresh = True
      self._pending_reset_ids = None
      return

    assert isinstance(env_ids, torch.Tensor)
    if env_ids.numel() == 0:
      return
    self._needs_refresh[env_ids] = True
    if not self.sync_phase:
      self._elapsed_s[env_ids] = 0.0
      return
    if not self._needs_full_refresh:
      if self._pending_reset_ids is None:
        self._pending_reset_ids = env_ids
      else:
        self._pending_reset_ids = torch.nonzero(self._needs_refresh, as_tuple=True)[0]

  def plan_next_refresh(
    self, env: ManagerBasedRlEnv
  ) -> tuple[Literal["all", "none", "partial"], torch.Tensor | None]:
    """Read-only peek of which worlds need depth rendering on the current step."""
    if not self.sync_phase:
      return "all", None
    if self._needs_full_refresh or self._last_step_counter < 0:
      return "all", None
    step_counter = int(env.common_step_counter)
    next_elapsed = self._global_elapsed_s + (
      env.step_dt if step_counter != self._last_step_counter else 0.0
    )
    if next_elapsed >= self.update_dt - 1e-6:
      return "all", None
    if self._pending_reset_ids is not None and self._pending_reset_ids.numel() > 0:
      return "partial", self._pending_reset_ids
    return "none", None

  def matches_tensor(self, tensor: torch.Tensor) -> bool:
    """Return True iff ``tensor`` is the exact depth buffer last returned by this term."""
    cur = self._buffers[self._active_buf]
    return (
      tensor.data_ptr() == self._last_returned_ptr
      and tensor.shape == cur.shape
      and tensor.device == cur.device
    )

  def get_refresh_hint(
    self,
  ) -> tuple[Literal["all", "none", "partial"], torch.Tensor | None]:
    """Return the refresh mode and optional partial env IDs from the latest observation."""
    return self._last_refresh_mode, self._last_refresh_ids

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "cam_front_depth",
    update_hz: float = 20.0,
    near_clip: float = 0.1,
    d_max: float = 3.0,
    sync_phase: bool = True,
  ) -> torch.Tensor:
    del sensor_name, update_hz, near_clip, d_max, sync_phase
    # ObservationManager.__init__ invokes terms once before observation_manager exists
    # solely to infer tensor shape. Return the preallocated buffer without advancing clock.
    if not hasattr(env, "observation_manager"):
      return self._cached_depth

    step_counter = int(env.common_step_counter)

    if self.sync_phase:
      if step_counter != self._last_step_counter:
        if self._last_step_counter >= 0:
          self._global_elapsed_s += env.step_dt
        self._last_step_counter = step_counter

      periodic_due = self._global_elapsed_s >= self.update_dt - 1e-6
      if self._needs_full_refresh or periodic_due:
        sensor: CameraSensor = env.scene[self.sensor_name]
        raw = sensor.data.depth
        assert raw is not None, f"CameraSensor '{self.sensor_name}' has no depth data."
        next_idx = 1 - self._active_buf
        normalize_depth_tensor(
          raw, near_clip=self.near_clip, d_max=self.d_max, out=self._buffers[next_idx]
        )
        self._active_buf = next_idx
        self._cached_depth = self._buffers[next_idx]

        if self._needs_full_refresh:
          self._global_elapsed_s = 0.0
        else:
          self._global_elapsed_s = max(0.0, self._global_elapsed_s - self.update_dt)
        self._needs_full_refresh = False
        self._pending_reset_ids = None
        self._needs_refresh.fill_(False)
        self.refresh_count += 1
        self._last_refresh_mode = "all"
        self._last_refresh_ids = None
      elif self._pending_reset_ids is not None and self._pending_reset_ids.numel() > 0:
        ids = self._pending_reset_ids
        sensor = env.scene[self.sensor_name]
        raw = sensor.data.depth
        assert raw is not None, f"CameraSensor '{self.sensor_name}' has no depth data."
        next_idx = 1 - self._active_buf
        self._buffers[next_idx].copy_(self._buffers[self._active_buf])
        self._buffers[next_idx][ids] = normalize_depth_tensor(
          raw[ids], near_clip=self.near_clip, d_max=self.d_max
        )
        self._active_buf = next_idx
        self._cached_depth = self._buffers[next_idx]

        self._needs_refresh[ids] = False
        self._pending_reset_ids = None
        self.refresh_count += 1
        self._last_refresh_mode = "partial"
        self._last_refresh_ids = ids
      else:
        self._last_refresh_mode = "none"
        self._last_refresh_ids = None

      self._last_returned_ptr = self._cached_depth.data_ptr()
      return self._cached_depth

    # Legacy per-env phase mode (sync_phase=False).
    if step_counter != self._last_step_counter:
      if self._last_step_counter >= 0:
        self._elapsed_s[~self._needs_refresh] += env.step_dt
      self._last_step_counter = step_counter

    refresh_mask = self._needs_refresh | (self._elapsed_s >= self.update_dt - 1e-6)
    if torch.any(refresh_mask):
      sensor = env.scene[self.sensor_name]
      raw = sensor.data.depth
      assert raw is not None, f"CameraSensor '{self.sensor_name}' has no depth data."
      next_idx = 1 - self._active_buf
      if bool(refresh_mask.all()):
        normalize_depth_tensor(
          raw, near_clip=self.near_clip, d_max=self.d_max, out=self._buffers[next_idx]
        )
        self._last_refresh_mode = "all"
        self._last_refresh_ids = None
      else:
        ids = torch.nonzero(refresh_mask, as_tuple=True)[0]
        self._buffers[next_idx].copy_(self._buffers[self._active_buf])
        self._buffers[next_idx][ids] = normalize_depth_tensor(
          raw[ids], near_clip=self.near_clip, d_max=self.d_max
        )
        self._last_refresh_mode = "partial"
        self._last_refresh_ids = ids
      self._active_buf = next_idx
      self._cached_depth = self._buffers[next_idx]

      periodic_mask = refresh_mask & ~self._needs_refresh
      self._elapsed_s[self._needs_refresh] = 0.0
      self._elapsed_s[periodic_mask] = (
        self._elapsed_s[periodic_mask] - self.update_dt
      ).clamp(min=0.0)
      self._needs_refresh[refresh_mask] = False
      self.refresh_count += 1
    else:
      self._last_refresh_mode = "none"
      self._last_refresh_ids = None

    self._last_returned_ptr = self._cached_depth.data_ptr()
    return self._cached_depth
