"""Official mjlab CameraSensor wrapper enforcing CReF's 20 Hz depth stream."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import CameraSensor, CameraSensorCfg

from cref_mjlab.robots.g1 import (
  CAM_FRONT_DEPTH_FOVY,
  CAM_FRONT_DEPTH_POS,
  CAM_FRONT_DEPTH_QUAT,
)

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
  return depth.permute(0, 3, 1, 2).contiguous()


class DepthObservationTerm(ManagerTermBase):
  """20 Hz sample-and-hold depth observation term (Section II.B.1 & II.D)."""

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "cam_front_depth"))
    self.update_hz: float = float(params.get("update_hz", 20.0))
    self.update_dt: float = 1.0 / self.update_hz
    self.near_clip: float = float(params.get("near_clip", 0.1))
    self.d_max: float = float(params.get("d_max", 3.0))

    sensor: CameraSensor = env.scene[self.sensor_name]
    h, w = sensor.cfg.height, sensor.cfg.width
    default_val = 0.5  # Normalized value corresponding to d_max / d_max - 0.5 = 0.5.
    self._cached_depth = torch.full(
      (self.num_envs, 1, h, w), default_val, device=self.device, dtype=torch.float32
    )
    self._elapsed_s = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
    self._needs_refresh = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
    self._last_step_counter: int = -1
    self.refresh_count: int = 0

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._elapsed_s[env_ids] = 0.0
    self._needs_refresh[env_ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str = "cam_front_depth",
    update_hz: float = 20.0,
    near_clip: float = 0.1,
    d_max: float = 3.0,
  ) -> torch.Tensor:
    del sensor_name, update_hz, near_clip, d_max
    # ObservationManager.__init__ invokes terms once before observation_manager exists
    # solely to infer tensor shape. Return the preallocated buffer without advancing clock.
    if not hasattr(env, "observation_manager"):
      return self._cached_depth

    step_counter = int(env.common_step_counter)
    # Advance elapsed time at most once per simulation control step for non-reset envs.
    if step_counter != self._last_step_counter:
      if self._last_step_counter >= 0:
        self._elapsed_s[~self._needs_refresh] += env.step_dt
      self._last_step_counter = step_counter

    refresh_mask = self._needs_refresh | (self._elapsed_s >= self.update_dt - 1e-6)
    if torch.any(refresh_mask):
      sensor: CameraSensor = env.scene[self.sensor_name]
      raw = sensor.data.depth
      assert raw is not None, f"CameraSensor '{self.sensor_name}' has no depth data."
      if bool(refresh_mask.all()):
        self._cached_depth.copy_(
          normalize_depth_tensor(raw, near_clip=self.near_clip, d_max=self.d_max)
        )
      else:
        self._cached_depth[refresh_mask] = normalize_depth_tensor(
          raw[refresh_mask], near_clip=self.near_clip, d_max=self.d_max
        )
      # Reset timer for freshly reset envs; preserve remainder phase for periodic envs.
      periodic_mask = refresh_mask & ~self._needs_refresh
      self._elapsed_s[self._needs_refresh] = 0.0
      self._elapsed_s[periodic_mask] = (
        self._elapsed_s[periodic_mask] - self.update_dt
      ).clamp(min=0.0)
      self._needs_refresh[refresh_mask] = False
      self.refresh_count += 1

    return self._cached_depth
