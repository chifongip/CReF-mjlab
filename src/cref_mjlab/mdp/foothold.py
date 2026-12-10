"""Terrain-Aware Foothold Placement Reward (CReF Section II.C, Eq. 17-23)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactSensor, RayCastSensor

from cref_mjlab.mdp.rewards import _is_terrain_type, foot_vertical_contact_mask

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.viewer.debug_visualizer import DebugVisualizer

_EYE3_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_eye3(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
  key = (device, dtype)
  eye = _EYE3_CACHE.get(key)
  if eye is None:
    eye = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
    _EYE3_CACHE[key] = eye
  return eye


def extract_foothold_candidates(
  points_local: torch.Tensor,
  points_world: torch.Tensor,
  valid_mask: torch.Tensor,
  forward_min_x: torch.Tensor,
  window_x_steps: int = 7,
  window_y_steps: int = 3,
  r_th: float = 0.015,
  eta_th: float = 0.95,
  h_min: torch.Tensor | float = -0.55,
  min_points_per_window: int | None = None,
  forward_eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Extract supportable foothold candidate means from foot point-cloud grids.

  Implements CReF Section II.C (Eq. 17-21) with center-based forward gating:
  - Partitions valid ray hits into overlapping 24 cm x 8 cm (7x3) windows at 4 cm stride.
  - Computes per-window mean and covariance, eigen-decomposition, and roughness.
  - Filters windows by full-window point count, window-center forward distance
    (mu_local_x >= forward_min_x - forward_eps), roughness < r_th, |v_{1,z}| > eta_th,
    and mu_z > h_min.

  Args:
    points_local: [M, Nx, Ny, 3] point coordinates in foot-yaw frame.
    points_world: [M, Nx, Ny, 3] point coordinates in world frame.
    valid_mask: [M, Nx, Ny] boolean mask of valid ray hits.
    forward_min_x: [M] minimum window-center local X forward distance retained.
    window_x_steps: Window length in grid cells (7 cells at 4 cm = 24 cm span).
    window_y_steps: Window width in grid cells (3 cells at 4 cm = 8 cm span).
    r_th: Roughness threshold sqrt(max(lambda_1, 0)) < r_th.
    eta_th: Normal vertical alignment threshold |v_{1,z}| > eta_th.
    h_min: [M] or scalar minimum acceptable world z mean (reject recessed floors).
    min_points_per_window: Minimum valid points required to form a window covariance
      (defaults to ``window_x_steps * window_y_steps`` so partial windows straddling
      missing-ray boundaries are rejected).
    forward_eps: Small tolerance (m) absorbing float32 grid/rotation rounding at exact
      ``forward_min_x`` boundaries without admitting preceding 4 cm grid columns.

  Returns:
    cand_pos_w: [M, K, 3] candidate world means (zeroed where invalid).
    cand_valid: [M, K] boolean acceptance mask over K candidate windows.
  """
  if points_local.shape[0] == 0:
    empty_pos = points_world.new_zeros((0, 0, 3))
    empty_valid = points_world.new_zeros((0, 0), dtype=torch.bool)
    return empty_pos, empty_valid

  m_count = points_local.shape[0]
  dtype = points_world.dtype
  v_f = valid_mask.to(dtype)  # [M, Nx, Ny]

  # Center each foot's point cloud around its masked valid mean to keep coordinates
  # O(1 m) and avoid float32 cancellation in E[p p^T] - E[p]E[p]^T.
  pts_zeroed = torch.where(valid_mask.unsqueeze(-1), points_world, 0.0)
  total_valid = v_f.sum(dim=(1, 2), keepdim=True).clamp(min=1.0).unsqueeze(-1)
  origin = pts_zeroed.sum(dim=(1, 2), keepdim=True) / total_valid  # [M, 1, 1, 3]
  p = torch.where(valid_mask.unsqueeze(-1), points_world - origin, 0.0)
  px, py, pz = p[..., 0], p[..., 1], p[..., 2]
  lx = torch.where(valid_mask, points_local[..., 0], 0.0)

  # Pack 11 sufficient-statistic channels [v, x, y, z, xx, xy, xz, yy, yz, zz, local_x]
  # and sum over every (window_x_steps x window_y_steps) stride-1 window via avg_pool2d.
  feats = torch.stack(
    (v_f, px, py, pz, px * px, px * py, px * pz, py * py, py * pz, pz * pz, lx),
    dim=1,
  )
  area = float(window_x_steps * window_y_steps)
  sums = F.avg_pool2d(
    feats, kernel_size=(window_x_steps, window_y_steps), stride=1
  ) * area  # [M, 11, Wx, Wy]
  sums = sums.flatten(2).transpose(1, 2)  # [M, K, 11]
  num_win = sums.shape[1]

  counts = sums[..., 0]  # [M, K]
  min_pts = (
    window_x_steps * window_y_steps
    if min_points_per_window is None
    else min_points_per_window
  )
  has_enough = counts >= (min_pts - 0.5)
  denom_mean = counts.clamp(min=1.0).unsqueeze(-1)
  mu_rel = sums[..., 1:4] / denom_mean  # [M, K, 3]
  mu = mu_rel + origin.squeeze(1)  # [M, K, 3]
  mu_local_x = sums[..., 10] / counts.clamp(min=1.0)  # [M, K]

  # Eq. (17): Sample covariance (sum(p p^T) - n * mu_rel mu_rel^T) / max(n - 1, 1).
  denom_cov = (counts - 1.0).clamp(min=1.0)
  mx, my, mz = mu_rel[..., 0], mu_rel[..., 1], mu_rel[..., 2]
  c00 = (sums[..., 4] - counts * mx * mx) / denom_cov
  c01 = (sums[..., 5] - counts * mx * my) / denom_cov
  c02 = (sums[..., 6] - counts * mx * mz) / denom_cov
  c11 = (sums[..., 7] - counts * my * my) / denom_cov
  c12 = (sums[..., 8] - counts * my * mz) / denom_cov
  c22 = (sums[..., 9] - counts * mz * mz) / denom_cov
  cov = torch.stack(
    (
      torch.stack((c00, c01, c02), dim=-1),
      torch.stack((c01, c11, c12), dim=-1),
      torch.stack((c02, c12, c22), dim=-1),
    ),
    dim=-2,
  )
  eye = _get_eye3(points_world.device, dtype)
  cov = torch.where(has_enough.view(m_count, num_win, 1, 1), cov, eye)

  # Eq. (18): Closed-form 3x3 symmetric eigendecomposition (avoids cuSOLVER O(GB) workspace).
  lambda_1, normal_1 = _sym_eigh_3x3_smallest(cov)

  # Eq. (19): Roughness rho = sqrt(max(lambda_1, 0)).
  roughness = torch.sqrt(lambda_1.clamp(min=0.0))

  h_min_t = torch.as_tensor(h_min, device=points_world.device, dtype=dtype)
  if h_min_t.ndim == 0:
    h_min_t = h_min_t.view(1, 1)
  else:
    h_min_t = h_min_t.view(m_count, 1)

  # Eq. (20): Planar, approximately horizontal, not recessed, and center ahead of forward_min_x.
  center_forward_ok = mu_local_x >= (forward_min_x.view(-1, 1) - forward_eps)
  cand_valid = (
    has_enough
    & center_forward_ok
    & (roughness < r_th)
    & (normal_1[..., 2].abs() > eta_th)
    & (mu[..., 2] > h_min_t)
  )
  cand_pos_w = torch.where(cand_valid.unsqueeze(-1), mu, 0.0)
  return cand_pos_w, cand_valid


def _sym_eigh_3x3_smallest(cov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Exact vectorized smallest eigenvalue and eigenvector for symmetric 3x3 matrices."""
  q = (cov[..., 0, 0] + cov[..., 1, 1] + cov[..., 2, 2]) / 3.0
  b = cov.clone()
  b[..., 0, 0] -= q
  b[..., 1, 1] -= q
  b[..., 2, 2] -= q
  p2 = (b * b).sum(dim=(-2, -1)) / 6.0
  p = torch.sqrt(p2.clamp(min=1e-24))
  c = b / p.unsqueeze(-1).unsqueeze(-1)
  det_c = (
    c[..., 0, 0] * (c[..., 1, 1] * c[..., 2, 2] - c[..., 1, 2] * c[..., 2, 1])
    - c[..., 0, 1] * (c[..., 1, 0] * c[..., 2, 2] - c[..., 1, 2] * c[..., 2, 0])
    + c[..., 0, 2] * (c[..., 1, 0] * c[..., 2, 1] - c[..., 1, 1] * c[..., 2, 0])
  )
  r = (0.5 * det_c).clamp(-1.0, 1.0)
  phi = torch.acos(r) / 3.0
  lambda_1 = torch.where(
    p2 > 1e-20, q + 2.0 * p * torch.cos(phi + 2.0 * math.pi / 3.0), q
  )

  m = cov.clone()
  m[..., 0, 0] -= lambda_1
  m[..., 1, 1] -= lambda_1
  m[..., 2, 2] -= lambda_1
  r0, r1, r2 = m[..., 0, :], m[..., 1, :], m[..., 2, :]
  c01 = torch.cross(r0, r1, dim=-1)
  c12 = torch.cross(r1, r2, dim=-1)
  c20 = torch.cross(r2, r0, dim=-1)
  norms = torch.stack(
    [(c01 * c01).sum(dim=-1), (c12 * c12).sum(dim=-1), (c20 * c20).sum(dim=-1)],
    dim=-1,
  )
  stacked = torch.stack([c01, c12, c20], dim=-2)
  best_idx = norms.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*norms.shape[:-1], 1, 3)
  v1 = torch.gather(stacked, -2, best_idx).squeeze(-2)
  v1_norm = v1.norm(dim=-1, keepdim=True)
  fallback = torch.zeros_like(v1)
  v1 = torch.where(v1_norm > 1e-12, v1 / v1_norm.clamp(min=1e-12), fallback)
  return lambda_1, v1


class FootholdPlacementReward(ManagerTermBase):
  """Stateful Terrain-Aware Foothold Placement Reward (Eq. 17-23)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.ray_sensor_name: str = str(params.get("ray_sensor_name", "foot_pointcloud"))
    self.contact_sensor_name: str = str(
      params.get("contact_sensor_name", "feet_ground_contact")
    )
    self.command_name: str = str(params.get("command_name", "twist"))
    self.r_th: float = float(params.get("r_th", 0.015))
    self.eta_th: float = float(params.get("eta_th", 0.95))
    self.recess_margin: float = float(params.get("recess_margin", 0.55))
    self.s_xz: float = float(params.get("s_xz", 0.04))
    self.min_cmd_speed: float = float(params.get("min_cmd_speed", 0.1))
    self.min_air_time_s: float = float(params.get("min_air_time_s", 0.20))
    self.forward_gate_time_s: float = float(params.get("forward_gate_time_s", 0.5))
    self.forward_margin_max: float = float(params.get("forward_margin_max", 0.15))
    self.forward_eps: float = float(params.get("forward_eps", 1e-4))
    self.climb_bonus_scale: float = float(params.get("climb_bonus_scale", 1.0))
    self.climb_elev_thresh_m: float = float(params.get("climb_elev_thresh_m", 0.035))
    self.contact_force_threshold: float = float(
      params.get("contact_force_threshold", 5.0)
    )
    self.window_x_steps: int = int(params.get("window_x_steps", 7))
    self.window_y_steps: int = int(params.get("window_y_steps", 3))
    self.min_points_per_window: int = int(
      params.get("min_points_per_window", self.window_x_steps * self.window_y_steps)
    )
    self._debug_vis_enabled: bool = bool(params.get("debug_vis", False))
    self.vis_history_len: int = max(0, int(params.get("vis_history_len", 10)))

    self.robot: Entity = env.scene["robot"]
    site_ids, site_names = self.robot.find_sites(
      ("left_foot_center", "right_foot_center"), preserve_order=True
    )
    if len(site_ids) != 2:
      raise ValueError(f"Expected 2 foot center sites, got {site_names}")
    self.foot_site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)

    ray_sensor: RayCastSensor = env.scene[self.ray_sensor_name]
    self.nx, self.ny = self._infer_grid_shape(ray_sensor)
    wx = self.nx - self.window_x_steps + 1
    wy = self.ny - self.window_y_steps + 1
    if wx <= 0 or wy <= 0:
      raise ValueError(
        f"Foot pointcloud grid ({self.nx}, {self.ny}) smaller than window "
        f"({self.window_x_steps}, {self.window_y_steps})."
      )
    self.num_windows = wx * wy

    self._prev_raw_contact = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )
    self._prev_contact = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )
    self._air_time = torch.zeros(
      self.num_envs, 2, dtype=torch.float32, device=self.device
    )
    self._last_td_foot = torch.full(
      (self.num_envs,), -1, dtype=torch.long, device=self.device
    )
    self._cand_pos_w = torch.zeros(
      self.num_envs, 2, self.num_windows, 3, dtype=torch.float32, device=self.device
    )
    self._cand_valid = torch.zeros(
      self.num_envs, 2, self.num_windows, dtype=torch.bool, device=self.device
    )
    self._liftoff_fwd_xy = torch.zeros(
      self.num_envs, 2, 2, dtype=torch.float32, device=self.device
    )
    self._liftoff_fwd_xy[..., 0] = 1.0
    self._last_td_z = torch.zeros(
      self.num_envs, 2, dtype=torch.float32, device=self.device
    )
    self._has_last_td = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )
    self.last_touchdown_dist = torch.zeros(
      self.num_envs, 2, dtype=torch.float32, device=self.device
    )

    self._vis_hist_cand_pos = torch.zeros(
      self.num_envs, self.vis_history_len, 3, dtype=torch.float32, device=self.device
    )
    self._vis_hist_actual_pos = torch.zeros(
      self.num_envs, self.vis_history_len, 3, dtype=torch.float32, device=self.device
    )
    self._vis_hist_foot_idx = torch.zeros(
      self.num_envs, self.vis_history_len, dtype=torch.long, device=self.device
    )
    self._vis_hist_valid = torch.zeros(
      self.num_envs, self.vis_history_len, dtype=torch.bool, device=self.device
    )
    self._vis_hist_count = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )

  @staticmethod
  def _infer_grid_shape(ray_sensor: RayCastSensor) -> tuple[int, int]:
    offsets = ray_sensor._local_offsets  # [N, 3]
    xs = torch.unique(torch.round(offsets[:, 0] * 1000))
    ys = torch.unique(torch.round(offsets[:, 1] * 1000))
    nx, ny = int(xs.numel()), int(ys.numel())
    if nx * ny != ray_sensor.num_rays_per_frame:
      raise ValueError(
        f"Foot pointcloud offsets ({ray_sensor.num_rays_per_frame}) do not form a "
        f"regular grid ({nx}x{ny})."
      )
    return nx, ny

  @staticmethod
  def _select_best_candidates(
    foot_pos: torch.Tensor,
    cands: torch.Tensor,
    valid: torch.Tensor,
    fwd_xy: torch.Tensor,
    tie_tol: float = 1e-4,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact min x-z distance (Eq. 22) and laterally tie-broken candidate index."""
    diff = foot_pos.unsqueeze(1) - cands  # [M, K, 3]
    dx = diff[..., 0] * fwd_xy[:, 0:1] + diff[..., 1] * fwd_xy[:, 1:2]
    dy = -diff[..., 0] * fwd_xy[:, 1:2] + diff[..., 1] * fwd_xy[:, 0:1]
    dz = diff[..., 2]
    dist_xz = torch.sqrt(dx * dx + dz * dz + 1e-12)
    dist_xz = torch.where(valid, dist_xz, torch.full_like(dist_xz, 1e6))

    min_dist, _ = dist_xz.min(dim=-1)  # [M]
    near_min = valid & (dist_xz <= (min_dist.unsqueeze(-1) + tie_tol))
    tie_score = torch.where(near_min, dy.abs(), torch.full_like(dy, 1e6))
    _, best_idx = tie_score.min(dim=-1)  # [M]
    return min_dist, best_idx

  def _record_vis_history(
    self,
    td_env: torch.Tensor,
    td_foot: torch.Tensor,
    cand_pos: torch.Tensor,
    actual_pos: torch.Tensor,
  ) -> None:
    """Append valid touchdown (selected candidate, actual placement) pairs to ring buffer."""
    # Process one foot index at a time so simultaneous dual-foot touchdowns in the
    # same environment write to consecutive slots rather than colliding.
    for foot_idx in (0, 1):
      mask = td_foot == foot_idx
      if not torch.any(mask):
        continue
      envs = td_env[mask]
      slots = self._vis_hist_count[envs] % self.vis_history_len
      self._vis_hist_cand_pos[envs, slots] = cand_pos[mask]
      self._vis_hist_actual_pos[envs, slots] = actual_pos[mask]
      self._vis_hist_foot_idx[envs, slots] = foot_idx
      self._vis_hist_valid[envs, slots] = True
      self._vis_hist_count[envs] += 1

  def debug_vis(self, visualizer: DebugVisualizer) -> None:
    """Visualize all valid foothold candidates plus the last N selected and actual placements.

    For each visualized environment, renders spheres only:
    - All current valid liftoff-extracted candidates: yellow (bright/larger in swing,
      muted/smaller in stance).
    - Up to ``vis_history_len`` (default 10) most recent completed touchdowns across
      both feet: green sphere for each selected candidate and cyan (left) / orange
      (right) sphere for each actual foot placement.
    """
    if not self._debug_vis_enabled:
      return

    actual_colors = (
      (0.10, 0.85, 0.95, 1.0),  # Left foot (cyan)
      (1.00, 0.55, 0.10, 1.0),  # Right foot (orange)
    )
    cand_selected_color = (0.15, 1.00, 0.25, 0.55)
    all_cand_swing_color = (0.95, 0.85, 0.20, 0.60)
    all_cand_stance_color = (0.60, 0.55, 0.25, 0.35)

    for env_idx in visualizer.get_env_indices(self.num_envs):
      for foot_idx in (0, 1):
        cand_valid = self._cand_valid[env_idx, foot_idx]
        if not bool(torch.any(cand_valid).item()):
          continue
        cands = self._cand_pos_w[env_idx, foot_idx][cand_valid].detach().cpu().numpy()
        swinging = not bool(self._prev_contact[env_idx, foot_idx].item())
        color = all_cand_swing_color if swinging else all_cand_stance_color
        radius = 0.009 if swinging else 0.006
        for pt in cands:
          visualizer.add_sphere(center=pt, radius=radius, color=color)

      if self.vis_history_len <= 0:
        continue
      valid = self._vis_hist_valid[env_idx]
      if not bool(torch.any(valid).item()):
        continue

      count = int(self._vis_hist_count[env_idx].item())
      if count > 0:
        n = min(count, self.vis_history_len)
        start = count % self.vis_history_len if count >= self.vis_history_len else 0
        order = [(start + i) % self.vis_history_len for i in range(n)]
        indices = [idx for idx in order if bool(valid[idx].item())]
      else:
        indices = torch.where(valid)[0].tolist()

      cand_all = self._vis_hist_cand_pos[env_idx].detach().cpu().numpy()
      actual_all = self._vis_hist_actual_pos[env_idx].detach().cpu().numpy()
      foot_all = self._vis_hist_foot_idx[env_idx].detach().cpu().numpy()

      for idx in indices:
        foot_idx = int(foot_all[idx])
        visualizer.add_sphere(
          center=cand_all[idx], radius=0.016, color=cand_selected_color
        )
        visualizer.add_sphere(
          center=actual_all[idx], radius=0.012, color=actual_colors[foot_idx]
        )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False
    self._prev_contact[env_ids] = False
    self._air_time[env_ids] = 0.0
    self._last_td_foot[env_ids] = -1
    self._cand_pos_w[env_ids] = 0.0
    self._cand_valid[env_ids] = False
    self._liftoff_fwd_xy[env_ids, :, 0] = 1.0
    self._liftoff_fwd_xy[env_ids, :, 1] = 0.0
    self._last_td_z[env_ids] = 0.0
    self._has_last_td[env_ids] = False
    self.last_touchdown_dist[env_ids] = 0.0
    self._vis_hist_cand_pos[env_ids] = 0.0
    self._vis_hist_actual_pos[env_ids] = 0.0
    self._vis_hist_foot_idx[env_ids] = 0
    self._vis_hist_valid[env_ids] = False
    self._vis_hist_count[env_ids] = 0

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    contact_sensor: ContactSensor = env.scene[self.contact_sensor_name]
    force = contact_sensor.data.force
    assert force is not None
    # force shape: [B, 2, 3] (global frame via reduce="netforce")
    # Apply 2-step OR contact filter so 1-step MuJoCo contact drops do not trigger
    # spurious liftoff candidate refreshes or touchdown rewards.
    raw_contact = foot_vertical_contact_mask(force, self.contact_force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    liftoff = self._prev_contact & ~in_contact  # [B, 2]
    touchdown = ~self._prev_contact & in_contact  # [B, 2]

    # Track per-foot air time identically to FeetAirTimeReward (incrementing before
    # touchdown scoring compensates the 1-step OR contact_filt delay).
    self._air_time = self._air_time + env.step_dt

    foot_pos_w = self.robot.data.site_pos_w[:, self.foot_site_ids]  # [B, 2, 3]

    if torch.any(liftoff):
      lo_env, lo_foot = torch.where(liftoff)
      ray_sensor: RayCastSensor = env.scene[self.ray_sensor_name]
      ray_data = ray_sensor.data
      n_rays = self.nx * self.ny
      # RayCastData stores [B, F * N, ...] in frame-major order.
      hit_pos_w = ray_data.hit_pos_w.view(self.num_envs, 2, n_rays, 3)
      dists = ray_data.distances.view(self.num_envs, 2, n_rays)
      frame_pos_w = ray_data.frame_pos_w  # [B, 2, 3]
      frame_quat_w = ray_data.frame_quat_w  # [B, 2, 4]

      sel_hits = hit_pos_w[lo_env, lo_foot]  # [M, N, 3]
      sel_valid = dists[lo_env, lo_foot] >= 0.0
      sel_fpos = frame_pos_w[lo_env, lo_foot]  # [M, 3]
      sel_fquat = frame_quat_w[lo_env, lo_foot]  # [M, 4]

      # Yaw-only forward (+X) axis in world XY plane from (w, x, y, z) quaternion.
      qw, qx, qy, qz = sel_fquat.unbind(dim=-1)
      fwd_xy = torch.stack(
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)], dim=-1
      )
      fwd_xy = fwd_xy / fwd_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      self._liftoff_fwd_xy[lo_env, lo_foot] = fwd_xy

      # Express hit positions in yaw-aligned foot-local x/y and keep world z.
      delta_w = sel_hits - sel_fpos.unsqueeze(1)  # [M, N, 3]
      # RayCastSensor uses ray_alignment="yaw" -> frame_quat_w is yaw-only quaternion.
      local_x = delta_w[..., 0] * fwd_xy[:, 0:1] + delta_w[..., 1] * fwd_xy[:, 1:2]
      local_y = -delta_w[..., 0] * fwd_xy[:, 1:2] + delta_w[..., 1] * fwd_xy[:, 0:1]
      # Note: GridPatternCfg meshgrid(x, y, indexing="xy") varies x fastest -> transpose (Ny, Nx) to (Nx, Ny).
      pts_world = sel_hits.view(-1, self.ny, self.nx, 3).transpose(1, 2).contiguous()
      pts_local = torch.stack(
        [local_x, local_y, sel_hits[..., 2]], dim=-1
      ).view(-1, self.ny, self.nx, 3).transpose(1, 2).contiguous()
      sel_valid = sel_valid.view(-1, self.ny, self.nx).transpose(1, 2).contiguous()

      cmd = env.command_manager.get_command(self.command_name)
      assert cmd is not None
      vx_cmd = cmd[lo_env, 0].clamp(min=0.0)
      # Stance-aware forward threshold: require candidate centers to advance past the
      # stance foot (when in contact and ahead of the lifting foot) by a speed-scaled
      # single-step margin capped at forward_margin_max.
      other_foot = 1 - lo_foot
      other_in_contact = in_contact[lo_env, other_foot]
      stance_delta_xy = (
        foot_pos_w[lo_env, other_foot, :2] - foot_pos_w[lo_env, lo_foot, :2]
      )
      x_stance_local = (
        stance_delta_xy[:, 0] * fwd_xy[:, 0] + stance_delta_xy[:, 1] * fwd_xy[:, 1]
      )
      x_base = torch.where(
        other_in_contact, x_stance_local.clamp(min=0.0), torch.zeros_like(x_stance_local)
      )
      step_margin = torch.clamp(
        self.forward_gate_time_s * vx_cmd, max=self.forward_margin_max
      )
      forward_min_x = x_base + step_margin
      h_min = foot_pos_w[lo_env, lo_foot, 2] - self.recess_margin

      cand_pos, cand_valid = extract_foothold_candidates(
        points_local=pts_local,
        points_world=pts_world,
        valid_mask=sel_valid,
        forward_min_x=forward_min_x,
        window_x_steps=self.window_x_steps,
        window_y_steps=self.window_y_steps,
        r_th=self.r_th,
        eta_th=self.eta_th,
        h_min=h_min,
        min_points_per_window=self.min_points_per_window,
        forward_eps=self.forward_eps,
      )
      self._cand_pos_w[lo_env, lo_foot] = cand_pos
      self._cand_valid[lo_env, lo_foot] = cand_valid

    reward = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    if torch.any(touchdown):
      td_env, td_foot = torch.where(touchdown)
      realized = foot_pos_w[td_env, td_foot]  # [M, 3]
      cands = self._cand_pos_w[td_env, td_foot]  # [M, K, 3]
      valid = self._cand_valid[td_env, td_foot]  # [M, K]
      fwd_xy = self._liftoff_fwd_xy[td_env, td_foot]  # [M, 2]

      min_dist, best_idx = self._select_best_candidates(
        foot_pos=realized,
        cands=cands,
        valid=valid,
        fwd_xy=fwd_xy,
      )
      has_cand = valid.any(dim=-1)
      if self._debug_vis_enabled and self.vis_history_len > 0 and torch.any(has_cand):
        sel_cand = cands[torch.arange(cands.shape[0], device=self.device), best_idx]
        self._record_vis_history(
          td_env=td_env[has_cand],
          td_foot=td_foot[has_cand],
          cand_pos=sel_cand[has_cand],
          actual_pos=realized[has_cand],
        )
      cmd = env.command_manager.get_command(self.command_name)
      assert cmd is not None
      is_forward = cmd[td_env, 0] >= self.min_cmd_speed
      air_time_ok = self._air_time[td_env, td_foot] >= (self.min_air_time_s - 1e-6)
      # Require left-right alternation across rewarded touchdowns so a one-leg
      # scooter/skating gait (repeatedly lifting one foot while sliding the other)
      # cannot farm foothold reward. Only rewarded touchdowns flip _last_td_foot so
      # sub-threshold chatter taps on the stance foot cannot unlock the same swing foot.
      alt_ok = self._last_td_foot[td_env] != td_foot
      rewarded = has_cand & is_forward & air_time_ok & alt_ok
      td_scale = torch.ones_like(min_dist)
      if self.climb_bonus_scale != 1.0:
        other_foot = 1 - td_foot
        other_in_contact = in_contact[td_env, other_foot]
        td_z = realized[:, 2]
        other_ref_z = torch.where(
          other_in_contact,
          foot_pos_w[td_env, other_foot, 2],
          self._last_td_z[td_env, other_foot],
        )
        own_prev_z = self._last_td_z[td_env, td_foot]
        has_both = self._has_last_td[td_env, td_foot] & self._has_last_td[td_env, other_foot]
        # Strictly ascending three-level stride (z_own_prev < z_other_ref < z_touchdown):
        # rewards true alternating k -> k+2 stair climbs without firing on flat,
        # stairs_down, gap, platform, or same-step climbs (even with brief flight).
        step_over_step_climb = (
          has_both
          & ((other_ref_z - own_prev_z) > self.climb_elev_thresh_m)
          & ((td_z - other_ref_z) > self.climb_elev_thresh_m)
        )
        stairs_up_mask = _is_terrain_type(env, "stairs_up")
        if stairs_up_mask is not None:
          step_over_step_climb = step_over_step_climb & stairs_up_mask[td_env]
        td_scale = torch.where(
          step_over_step_climb,
          torch.full_like(min_dist, self.climb_bonus_scale),
          td_scale,
        )
      self._last_td_z[td_env, td_foot] = realized[:, 2]
      td_rew = torch.where(
        rewarded,
        td_scale * torch.exp(-min_dist / self.s_xz),
        torch.zeros_like(min_dist),
      )
      if torch.any(rewarded):
        self._last_td_foot[td_env[rewarded]] = td_foot[rewarded]
      self.last_touchdown_dist[td_env, td_foot] = torch.where(
        has_cand, min_dist, torch.zeros_like(min_dist)
      )
      reward.index_add_(0, td_env, td_rew)

    first_contact = in_contact & ~self._has_last_td
    if torch.any(first_contact):
      self._last_td_z = torch.where(first_contact, foot_pos_w[..., 2], self._last_td_z)
    self._has_last_td |= in_contact
    self._air_time = torch.where(in_contact, torch.zeros_like(self._air_time), self._air_time)
    self._prev_contact.copy_(in_contact)
    # Divide by step_dt so touchdown foothold placement is a dt-invariant impulse under
    # scale_rewards_by_dt=True.
    return reward / env.step_dt
