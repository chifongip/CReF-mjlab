"""All 20 standard CReF Table I reward terms plus optional FCQR baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from weakref import WeakKeyDictionary

import torch
from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.tasks.velocity.mdp import UniformVelocityCommand
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi
from mjlab.utils.lab_api.string import resolve_matching_names_values

from cref_mjlab.robots.g1 import (
  ALL_JOINT_NAMES,
  ANKLE_X_JOINT_NAMES,
  G1_MODEL,
  HIP_XZ_JOINT_NAMES,
  LOWER_BODY_JOINT_NAMES,
  TARGET_BASE_HEIGHT,
  TARGET_FEET_Y_DISTANCE,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

_DEFAULT_ROBOT = SceneEntityCfg("robot")
_LOWER_CFG = SceneEntityCfg("robot", joint_names=LOWER_BODY_JOINT_NAMES)
_HIP_XZ_CFG = SceneEntityCfg("robot", joint_names=HIP_XZ_JOINT_NAMES)
_HIP_YAW_CFG = SceneEntityCfg(
  "robot", joint_names=("left_hip_yaw_joint", "right_hip_yaw_joint")
)
_ANKLE_X_CFG = SceneEntityCfg("robot", joint_names=ANKLE_X_JOINT_NAMES)
_FEET_BODY_CFG = SceneEntityCfg(
  "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
)
_TORSO_BODY_CFG = SceneEntityCfg("robot", body_names=("torso_link",))
_WAIST_YAW_CFG = SceneEntityCfg("robot", joint_names=("waist_yaw_joint",))


_ASSET_ID_CACHE: WeakKeyDictionary[
  Entity, dict[tuple[Literal["joint", "body", "site"], tuple[str, ...]], list[int]]
] = WeakKeyDictionary()
_LOWER_VEL_MAX_CACHE: dict[torch.device, torch.Tensor] = {}


def foot_vertical_contact_mask(force: torch.Tensor, threshold: float) -> torch.Tensor:
  """Return [B, 2] boolean contact mask using |F_z| > threshold.

  MuJoCo ContactSensor with ``reduce="netforce"`` reports primary->terrain reaction
  forces whose vertical component is negative under downward gravity load.
  """
  return torch.abs(force[:, :, 2]) > threshold


_KIND_TO_FINDER = {
  "joint": "find_joints",
  "body": "find_bodies",
  "site": "find_sites",
}


def _resolve_entity_ids(
  asset: Entity,
  cfg: SceneEntityCfg,
  kind: Literal["joint", "body", "site"],
  names: tuple[str, ...],
) -> list[int] | slice:
  raw_ids = getattr(cfg, f"{kind}_ids")
  if not isinstance(raw_ids, slice):
    return raw_ids
  per_asset = _ASSET_ID_CACHE.setdefault(asset, {})
  key = (kind, names)
  if key not in per_asset:
    finder = getattr(asset, _KIND_TO_FINDER[kind])
    ids, _ = finder(names, preserve_order=True)
    per_asset[key] = ids
  return per_asset[key]


def lin_vel_tracking_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  sigma_v: float = 0.25,
  v_s: float = 0.2,
  use_heading_gate: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Low-speed-aware planar linear velocity tracking reward (Table I).

  When ``use_heading_gate=True`` on heading-controlled obstacle terrains, scales moving
  velocity tracking by ``clamp(cos(heading - heading_target), min=0)`` so turning
  90-180 deg away from an obstacle cannot still earn full body-frame velocity reward.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  cmd_xy = cmd[:, :2]
  vel_xy = asset.data.root_link_lin_vel_b[:, :2]
  err = cmd_xy - vel_xy
  is_low_speed = (torch.norm(cmd_xy, dim=-1) < v_s).float()
  l1_err = torch.norm(err, p=1, dim=-1)
  l2_sq_err = torch.sum(err * err, dim=-1)
  blended = is_low_speed * l1_err + (1.0 - is_low_speed) * l2_sq_err
  rew = torch.exp(-blended / sigma_v)
  if use_heading_gate:
    cmd_term = env.command_manager.get_term(command_name)
    if isinstance(cmd_term, UniformVelocityCommand) and cmd_term.cfg.heading_command:
      heading_err = wrap_to_pi(asset.data.heading_w - cmd_term.heading_target)
      cos_gate = torch.cos(heading_err).clamp(min=0.0)
      apply_gate = (1.0 - is_low_speed) * cmd_term.is_heading_env.float()
      rew = (1.0 - apply_gate) * rew + apply_gate * (rew * cos_gate)
  return rew


def ang_vel_tracking_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  sigma_omega: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Yaw angular velocity tracking reward (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  err = asset.data.root_link_ang_vel_b[:, 2] - cmd[:, 2]
  return torch.exp(-(err * err) / sigma_omega)


def orientation_exp(
  env: ManagerBasedRlEnv,
  sigma: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Upright orientation reward: exp(-||r_xy^grav||_2^2 / sigma) (Table I L2 G1 adapt)."""
  asset: Entity = env.scene[asset_cfg.name]
  r_xy = asset.data.projected_gravity_b[:, :2]
  return torch.exp(-torch.sum(torch.square(r_xy), dim=-1) / sigma)


def torso_orientation_exp(
  env: ManagerBasedRlEnv,
  sigma: float = 0.05,
  torso_cfg: SceneEntityCfg = _TORSO_BODY_CFG,
  waist_yaw_cfg: SceneEntityCfg = _WAIST_YAW_CFG,
) -> torch.Tensor:
  """G1 torso uprightness + waist yaw alignment reward (adapted from RPL-mjlab).

  Computes exp(-(||r_xy^{grav, torso}||^2 + q_{waist_yaw}^2) / sigma), keeping
  torso_link (and cam_front_depth) level and forward-facing while leaving
  waist_roll/waist_pitch free to compensate for pelvis tilt on stairs/platforms.
  """
  asset: Entity = env.scene[torso_cfg.name]
  torso_ids = _resolve_entity_ids(asset, torso_cfg, "body", ("torso_link",))
  waist_yaw_ids = _resolve_entity_ids(asset, waist_yaw_cfg, "joint", ("waist_yaw_joint",))
  torso_quat = asset.data.body_link_quat_w[:, torso_ids[0]]  # [B, 4] (w, x, y, z)
  gravity_w = torso_quat.new_tensor((0.0, 0.0, -1.0)).expand(torso_quat.shape[0], 3)
  proj_grav_torso = quat_apply_inverse(torso_quat, gravity_w)
  q_waist_yaw = asset.data.joint_pos[:, waist_yaw_ids[0]]
  err = torch.sum(torch.square(proj_grav_torso[:, :2]), dim=-1) + torch.square(q_waist_yaw)
  return torch.exp(-err / sigma)


def torso_ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  torso_cfg: SceneEntityCfg = _TORSO_BODY_CFG,
) -> torch.Tensor:
  """Torso roll/pitch angular velocity squared penalty (from RPL-mjlab)."""
  asset: Entity = env.scene[torso_cfg.name]
  torso_ids = _resolve_entity_ids(asset, torso_cfg, "body", ("torso_link",))
  torso_quat = asset.data.body_link_quat_w[:, torso_ids[0]]
  torso_ang_vel_w = asset.data.body_link_ang_vel_w[:, torso_ids[0]]
  torso_ang_vel_b = quat_apply_inverse(torso_quat, torso_ang_vel_w)
  return torch.sum(torch.square(torso_ang_vel_b[:, :2]), dim=-1)


class FeetContactReward(ManagerTermBase):
  """Standing double-support + short-horizon (0.2 s) single-foot contact shaping (Table I).

  On standing commands (``||u_cmd|| < u_s``), requires both feet in raw vertical contact
  (``|F_z| > force_threshold``) so lifting a foot to micro-step in place forfeits the
  standing reward immediately. On moving/turning commands, applies the same 2-step OR
  contact filter (``contact | prev_contact``) as ``FeetAirTimeReward`` so 1-step
  micro-unloads cannot earn single-contact reward while bypassing air-time shaping.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.command_name: str = str(params.get("command_name", "twist"))
    self.u_s: float = float(params.get("u_s", 0.1))
    self.force_threshold: float = float(params.get("force_threshold", 1.0))
    self.max_stance_s: float = float(params.get("max_stance_s", 1.2))
    window_s: float = float(params.get("window_s", 0.2))
    self.window_steps: int = max(1, round(window_s / env.step_dt))
    self._history = torch.zeros(
      self.num_envs, self.window_steps, dtype=torch.bool, device=self.device
    )
    self._prev_raw_contact = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )
    self._stance_time = torch.zeros(
      self.num_envs, 2, dtype=torch.float32, device=self.device
    )
    self._cursor: int = 0

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._history[env_ids] = False
    self._prev_raw_contact[env_ids] = False
    self._stance_time[env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    cmd = env.command_manager.get_command(self.command_name)
    assert cmd is not None
    is_moving = torch.norm(cmd, dim=-1) >= self.u_s
    i_stand = (~is_moving).float()

    # Accumulate continuous stance time only during moving/turning commands so standing
    # does not pre-fill the timer; if either foot stays planted past max_stance_s, stop
    # awarding single-contact credit (blocks one-foot pivoting during in-place turns).
    active_contact = in_contact & is_moving.unsqueeze(-1)
    self._stance_time = torch.where(
      active_contact,
      self._stance_time + env.step_dt,
      torch.zeros_like(self._stance_time),
    )
    stance_ok = (self._stance_time <= self.max_stance_s + 1e-6).all(dim=-1)
    single_contact = (in_contact.sum(dim=-1) == 1) & stance_ok

    self._history[:, self._cursor] = single_contact
    self._cursor = (self._cursor + 1) % self.window_steps
    i_single_window = self._history.any(dim=-1).float()
    both_contact = (raw_contact.sum(dim=-1) == 2).float()

    return i_stand * both_contact + (1.0 - i_stand) * i_single_window


class FeetSwingClearanceReward(ManagerTermBase):
  """Dense single-support swing clearance above the local terrain ahead of the foot.

  Rewards lifting the swinging foot sole toward ``target_height_m`` above the highest
  terrain point in its own footprint plus a short look-ahead (``foot_pointcloud`` rays
  with foot-frame ``x in [window_x_min, window_x_max]``), on moving commands
  (``||u_cmd|| >= u_s``) during single support, while the swing foot is making
  progress (forward speed along the base heading or upward speed ``>= min_progress_speed``):

      I_moving * I_single * I(max(v_fwd, v_up) >= v_min)
        * clamp(z_sole - max_k z_terrain_k, 0, h_target) / h_target

  Measuring against the terrain ahead (instead of the stance foot) makes the target
  mean "above the next stair edge / platform lip" on obstacles and reduces to plain
  foot height on flat ground. Ray misses (no terrain within range, e.g. gap pits) are
  treated as infinitely deep. The progress guard replaces the former air-time cap:
  a hovering ("flamingo") leg earns nothing, while long gap or platform swings are
  still rewarded. Uses the same 2-step OR ``contact_filt`` as ``FeetContactReward``.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.command_name: str = str(params.get("command_name", "twist"))
    self.ray_sensor_name: str = str(params.get("ray_sensor_name", "foot_pointcloud"))
    self.u_s: float = float(params.get("u_s", 0.1))
    self.target_height_m: float = float(params.get("target_height_m", 0.08))
    self.flat_target_height_m: float = float(
      params.get("flat_target_height_m", self.target_height_m)
    )
    raw_flat_max = params.get("flat_max_height_m", None)
    raw_flat_decay = params.get("flat_decay_end_m", None)
    self.flat_max_height_m: float | None = float(raw_flat_max) if raw_flat_max is not None else None
    self.flat_decay_end_m: float | None = (
      float(raw_flat_decay) if raw_flat_decay is not None else None
    )
    self.flat_ray_sensor_name: str = str(params.get("flat_ray_sensor_name", "terrain_scan"))
    self.flat_height_tol: float = float(params.get("flat_height_tol", 0.04))
    self.obstacle_height_thresh_m: float = float(
      params.get("obstacle_height_thresh_m", 0.02)
    )
    self.window_x_min: float = float(params.get("window_x_min", -0.08))
    self.window_x_max: float = float(params.get("window_x_max", 0.20))
    self.min_progress_speed: float = float(params.get("min_progress_speed", 0.2))
    self.force_threshold: float = float(params.get("force_threshold", 1.0))
    if self.target_height_m <= 0.0 or self.flat_target_height_m <= 0.0:
      raise ValueError("target_height_m and flat_target_height_m must be strictly positive.")
    if self.flat_max_height_m is not None:
      if self.flat_decay_end_m is None or self.flat_decay_end_m <= self.flat_max_height_m:
        raise ValueError("flat_decay_end_m must be strictly greater than flat_max_height_m.")
    if self.window_x_max < self.window_x_min:
      raise ValueError("window_x_max must be >= window_x_min.")
    self.robot: Entity = env.scene["robot"]
    body_ids, _ = self.robot.find_bodies(
      ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
    )
    self.body_ids = torch.tensor(body_ids, dtype=torch.long, device=self.device)
    site_ids, _ = self.robot.find_sites(
      ("left_foot_center", "right_foot_center"), preserve_order=True
    )
    self.site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)

    ray_sensor: RayCastSensor = env.scene[self.ray_sensor_name]
    offsets = ray_sensor._local_offsets  # [N, 3] foot-yaw-frame ray offsets
    local_x = offsets[:, 0].to(self.device)
    self.window_mask = (local_x >= self.window_x_min - 1e-4) & (
      local_x <= self.window_x_max + 1e-4
    )
    if not bool(self.window_mask.any()):
      raise ValueError(
        f"No '{self.ray_sensor_name}' rays fall in x in [{self.window_x_min}, {self.window_x_max}]."
      )
    self.n_rays: int = int(ray_sensor.num_rays_per_frame)
    self._prev_raw_contact = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)
    single_contact = in_contact.sum(dim=-1) == 1
    swing = (~in_contact).float()  # [B, 2]

    # Highest terrain point under / just ahead of each foot, floored at the stance sole
    # height during single support so gap pits (-1.5 m / misses) and descending stair drops
    # cannot award free clearance when the swing foot droops below the takeoff level.
    ray_data = env.scene[self.ray_sensor_name].data
    hits_z = ray_data.hit_pos_w[..., 2].view(self.num_envs, 2, self.n_rays)
    dists = ray_data.distances.view(self.num_envs, 2, self.n_rays)
    valid = (dists >= 0.0) & self.window_mask
    terrain_z = torch.where(valid, hits_z, torch.full_like(hits_z, -torch.inf)).amax(dim=-1)
    sole_z = self.robot.data.site_pos_w[:, self.site_ids, 2]  # [B, 2]
    stance_z = (sole_z * in_contact.float()).sum(dim=-1, keepdim=True)
    ref_z = torch.maximum(terrain_z, stance_z)
    # Adaptive clearance target: use full target_height_m when an obstacle rises ahead
    # (stairs_up / platform step-up), and lower flat_target_height_m on flat / stairs_down / gap.
    obstacle_ahead = terrain_z > (stance_z + self.obstacle_height_thresh_m)
    eff_target = torch.where(
      obstacle_ahead,
      torch.full_like(ref_z, self.target_height_m),
      torch.full_like(ref_z, self.flat_target_height_m),
    )
    clearance_m = torch.clamp(sole_z - ref_z, min=0.0)
    raw_score = torch.minimum(clearance_m / eff_target, torch.ones_like(clearance_m))
    # On verified flat terrain only (exempting gaps, stairs_down, stairs_up, platforms),
    # decay clearance reward past flat_max_height_m so exaggerated high-stepping loses credit.
    if self.flat_max_height_m is not None and self.flat_decay_end_m is not None:
      is_flat = _is_flat_terrain(env, self.flat_ray_sensor_name, self.flat_height_tol)
      if is_flat is not None:
        apply_cap = is_flat.unsqueeze(-1) & (~obstacle_ahead)
        decay = torch.clamp(
          (self.flat_decay_end_m - clearance_m)
          / (self.flat_decay_end_m - self.flat_max_height_m),
          min=0.0,
          max=1.0,
        )
        raw_score = torch.where(apply_cap, raw_score * decay, raw_score)
    clearance = (raw_score * swing).sum(dim=-1)

    # Progress guard: swing foot moving forward (along base heading) or upward.
    qw, qx, qy, qz = self.robot.data.root_link_quat_w.unbind(dim=-1)
    fwd_xy = torch.stack([1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)], dim=-1)
    fwd_xy = fwd_xy / fwd_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    foot_vel = self.robot.data.body_link_lin_vel_w[:, self.body_ids]  # [B, 2, 3]
    v_fwd = (foot_vel[..., :2] * fwd_xy.unsqueeze(1)).sum(dim=-1)
    v_up = foot_vel[..., 2]
    progress = (torch.maximum(v_fwd, v_up) * swing).sum(dim=-1)
    progressing = progress >= self.min_progress_speed

    cmd = env.command_manager.get_command(self.command_name)
    assert cmd is not None
    is_moving = (torch.norm(cmd, dim=-1) >= self.u_s).float()
    return is_moving * (single_contact & progressing).float() * clearance


class FlatExcessSwingHeightPenalty(ManagerTermBase):
  """Dense penalty for excessive swing-foot height on verified flat terrain.

  On flat terrain (``_is_flat_terrain``) with no rising obstacle ahead, penalizes
  any single-support swinging foot sole exceeding ``max_height_m`` above
  ``ref_z = max(terrain_z, stance_z)``:

      I_moving * I_single * I_flat * sum_f I_swing^f * I(~obstacle_ahead^f)
        * max(z_sole^f - ref_z^f - max_height_m, 0)

  Unlike the upper decay in ``FeetSwingClearanceReward`` (which saturates at 0.0
  with zero gradient past ``flat_decay_end_m``), this term provides a non-vanishing
  linear downward gradient everywhere above ``max_height_m`` while remaining strictly
  zero for natural 4-11 cm flat swings, in-place turning lifts, standing, and all
  obstacle terrains (stairs, gaps, platforms). Uses the same 2-step OR
  ``contact_filt`` as ``FeetContactReward``.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.command_name: str = str(params.get("command_name", "twist"))
    self.ray_sensor_name: str = str(params.get("ray_sensor_name", "foot_pointcloud"))
    self.flat_ray_sensor_name: str = str(params.get("flat_ray_sensor_name", "terrain_scan"))
    self.flat_height_tol: float = float(params.get("flat_height_tol", 0.04))
    self.obstacle_height_thresh_m: float = float(
      params.get("obstacle_height_thresh_m", 0.02)
    )
    self.max_height_m: float = float(params.get("max_height_m", 0.11))
    self.u_s: float = float(params.get("u_s", 0.1))
    self.window_x_min: float = float(params.get("window_x_min", -0.08))
    self.window_x_max: float = float(params.get("window_x_max", 0.35))
    self.force_threshold: float = float(params.get("force_threshold", 1.0))
    if self.max_height_m <= 0.0:
      raise ValueError("max_height_m must be strictly positive.")
    if self.window_x_max < self.window_x_min:
      raise ValueError("window_x_max must be >= window_x_min.")

    self.robot: Entity = env.scene["robot"]
    site_ids, _ = self.robot.find_sites(
      ("left_foot_center", "right_foot_center"), preserve_order=True
    )
    self.site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)

    ray_sensor: RayCastSensor = env.scene[self.ray_sensor_name]
    offsets = ray_sensor._local_offsets  # [N, 3] foot-yaw-frame ray offsets
    local_x = offsets[:, 0].to(self.device)
    self.window_mask = (local_x >= self.window_x_min - 1e-4) & (
      local_x <= self.window_x_max + 1e-4
    )
    if not bool(self.window_mask.any()):
      raise ValueError(
        f"No '{self.ray_sensor_name}' rays fall in x in [{self.window_x_min}, {self.window_x_max}]."
      )
    self.n_rays: int = int(ray_sensor.num_rays_per_frame)
    self._prev_raw_contact = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    is_flat = _is_flat_terrain(env, self.flat_ray_sensor_name, self.flat_height_tol)
    if is_flat is None:
      return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    single_contact = in_contact.sum(dim=-1) == 1
    swing = (~in_contact).float()  # [B, 2]

    ray_data = env.scene[self.ray_sensor_name].data
    hits_z = ray_data.hit_pos_w[..., 2].view(self.num_envs, 2, self.n_rays)
    dists = ray_data.distances.view(self.num_envs, 2, self.n_rays)
    valid = (dists >= 0.0) & self.window_mask
    terrain_z = torch.where(valid, hits_z, torch.full_like(hits_z, -torch.inf)).amax(dim=-1)
    sole_z = self.robot.data.site_pos_w[:, self.site_ids, 2]  # [B, 2]
    stance_z = (sole_z * in_contact.float()).sum(dim=-1, keepdim=True)
    ref_z = torch.maximum(terrain_z, stance_z)

    obstacle_ahead = terrain_z > (stance_z + self.obstacle_height_thresh_m)
    excess_m = torch.clamp(sole_z - ref_z - self.max_height_m, min=0.0)
    active_swing = swing * is_flat.unsqueeze(-1).float() * (~obstacle_ahead).float()
    total_excess = (excess_m * active_swing).sum(dim=-1)

    cmd = env.command_manager.get_command(self.command_name)
    assert cmd is not None
    is_moving = (torch.norm(cmd, dim=-1) >= self.u_s).float()
    return is_moving * single_contact.float() * total_excess


def feet_y_distance_exp(
  env: ManagerBasedRlEnv,
  target_y: float = TARGET_FEET_Y_DISTANCE,
  asset_cfg: SceneEntityCfg = _FEET_BODY_CFG,
) -> torch.Tensor:
  """Lateral foot spacing reward exp(-10 * |d_y^feet - target_y|) (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = _resolve_entity_ids(
    asset, asset_cfg, "body", ("left_ankle_roll_link", "right_ankle_roll_link")
  )
  feet_pos = asset.data.body_link_pos_w[:, body_ids]  # [B, 2, 3]
  delta_w = feet_pos[:, 0] - feet_pos[:, 1]
  # Project onto robot lateral (+Y) axis in world XY plane from (w, x, y, z) quat.
  qw, qx, qy, qz = asset.data.root_link_quat_w.unbind(dim=-1)
  lat_x = 2.0 * (qx * qy - qw * qz)
  lat_y = 1.0 - 2.0 * (qx * qx + qz * qz)
  lateral_xy = torch.stack([lat_x, lat_y], dim=-1)
  lateral_xy = lateral_xy / lateral_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
  d_y = torch.abs(torch.sum(delta_w[:, :2] * lateral_xy, dim=-1))
  return torch.exp(-10.0 * torch.abs(d_y - target_y))


def base_height_exp(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  target_height: float = TARGET_BASE_HEIGHT,
  flat_target_height: float | None = None,
  ray_sensor_name: str | None = "terrain_scan",
  flat_height_tol: float = 0.04,
  sigma: float = 0.02,
  force_threshold: float = 1.0,
  asset_cfg: SceneEntityCfg = _FEET_BODY_CFG,
) -> torch.Tensor:
  """Base height above supporting feet exp(-(rel_h - target)^2 / sigma) (Eq. 5 G1 adapt).

  When ``flat_target_height`` is provided and ``ray_sensor_name`` reports verified flat
  terrain, switches target height from ``target_height`` (obstacle crouch headroom) to
  ``flat_target_height`` so nominal standing/walking aligns with ``default_joint_pos``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = _resolve_entity_ids(
    asset, asset_cfg, "body", ("left_ankle_roll_link", "right_ankle_roll_link")
  )
  feet_z = asset.data.body_link_pos_w[:, body_ids, 2]  # [B, 2]
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  supp_mask = foot_vertical_contact_mask(force, force_threshold).float()  # [B, 2]
  supp_count = supp_mask.sum(dim=-1)
  fallback_z = feet_z.min(dim=-1).values
  z_supp = torch.where(
    supp_count > 0.0,
    (supp_mask * feet_z).sum(dim=-1) / supp_count.clamp(min=1.0),
    fallback_z,
  )
  rel_h = asset.data.root_link_pos_w[:, 2] - z_supp
  eff_target: torch.Tensor | float = target_height
  if flat_target_height is not None and ray_sensor_name is not None:
    is_flat = _is_flat_terrain(env, ray_sensor_name, flat_height_tol)
    if is_flat is not None:
      eff_target = torch.where(
        is_flat,
        torch.full_like(rel_h, flat_target_height),
        torch.full_like(rel_h, target_height),
      )
  return torch.exp(-torch.square(rel_h - eff_target) / sigma)


def _is_flat_terrain(
  env: ManagerBasedRlEnv,
  ray_sensor_name: str = "terrain_scan",
  flat_height_tol: float = 0.04,
) -> torch.Tensor | None:
  """Return [B] boolean mask indicating flat local terrain via ``terrain_scan`` rays.

  Returns ``None`` if ``ray_sensor_name`` is absent from ``env.scene`` (e.g., minimal mocks).
  """
  try:
    ray_sensor: RayCastSensor = env.scene[ray_sensor_name]
  except (KeyError, AttributeError):
    return None
  ray_data = ray_sensor.data
  hits_z = ray_data.hit_pos_w[..., 2]  # [B, N]
  valid = ray_data.distances >= 0.0  # [B, N]
  has_miss = (~valid).any(dim=-1)
  z_max = torch.where(valid, hits_z, torch.full_like(hits_z, -torch.inf)).amax(dim=-1)
  z_min = torch.where(valid, hits_z, torch.full_like(hits_z, torch.inf)).amin(dim=-1)
  return (~has_miss) & ((z_max - z_min) < flat_height_tol)


def lin_vel_z_l2(
  env: ManagerBasedRlEnv,
  ray_sensor_name: str | None = "terrain_scan",
  flat_scale: float = 1.0,
  flat_height_tol: float = 0.04,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Vertical linear velocity squared penalty with optional flat-ground amplification (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  vz_sq = torch.square(asset.data.root_link_lin_vel_b[:, 2])
  if flat_scale != 1.0 and ray_sensor_name is not None:
    is_flat = _is_flat_terrain(env, ray_sensor_name, flat_height_tol)
    if is_flat is not None:
      scale = torch.where(is_flat, torch.full_like(vz_sq, flat_scale), torch.ones_like(vz_sq))
      return scale * vz_sq
  return vz_sq


def joint_vel_l2(
  env: ManagerBasedRlEnv,
  ray_sensor_name: str | None = "terrain_scan",
  flat_scale: float = 1.0,
  flat_height_tol: float = 0.04,
  asset_cfg: SceneEntityCfg = _LOWER_CFG,
) -> torch.Tensor:
  """Lower-body joint velocity squared penalty with optional flat-ground amplification (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", LOWER_BODY_JOINT_NAMES)
  qvel_sq = torch.sum(torch.square(asset.data.joint_vel[:, jnt_ids]), dim=-1)
  if flat_scale != 1.0 and ray_sensor_name is not None:
    is_flat = _is_flat_terrain(env, ray_sensor_name, flat_height_tol)
    if is_flat is not None:
      scale = torch.where(is_flat, torch.full_like(qvel_sq, flat_scale), torch.ones_like(qvel_sq))
      return scale * qvel_sq
  return qvel_sq


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """Roll/pitch angular velocity squared penalty (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=-1)


def action_smoothness_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Second-order action difference ||a_t - 2 a_{t-1} + a_{t-2}||^2 (Table I)."""
  a_t = env.action_manager.action
  a_1 = env.action_manager.prev_action
  a_2 = env.action_manager.prev_prev_action
  diff = a_t - 2.0 * a_1 + a_2
  return torch.sum(diff * diff, dim=-1)


class FeetAirTimeReward(ManagerTermBase):
  """Contact-filtered, dt-compensated air-time deadband penalty at touchdown (adapted from Table I).

  Evaluates ``(1 / dt) * sum_f I_first^f * ([threshold_s - T_air^f]_+ + overshoot_weight * [T_air^f - max_air_time_s]_+)``
  so steps shorter than ``threshold_s`` (shuffling) and prolonged one-leg hesitation
  past ``max_air_time_s`` are both penalized as true dt-invariant impulses under
  ``scale_rewards_by_dt = True``, with zero bonus for stalling on one leg.
  Applies a 2-step OR contact filter (``contact | prev_contact`` on ``|F_z| > force_threshold``)
  and gates touchdown evaluation to moving commands (``||u_cmd|| >= u_s``).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.command_name: str | None = params.get("command_name", "twist")
    self.u_s: float = float(params.get("u_s", 0.1))
    self.threshold_s: float = float(params.get("threshold_s", 0.4))
    self.max_air_time_s: float = float(params.get("max_air_time_s", 0.9))
    self.overshoot_weight: float = float(params.get("overshoot_weight", 0.5))
    raw_flat_thresh = params.get("flat_threshold_s", None)
    raw_flat_max = params.get("flat_max_air_time_s", None)
    raw_flat_over = params.get("flat_overshoot_weight", None)
    self.flat_threshold_s: float | None = (
      float(raw_flat_thresh) if raw_flat_thresh is not None else None
    )
    self.flat_max_air_time_s: float | None = (
      float(raw_flat_max) if raw_flat_max is not None else None
    )
    self.flat_overshoot_weight: float | None = (
      float(raw_flat_over) if raw_flat_over is not None else None
    )
    self.flat_scale: float = float(params.get("flat_scale", 1.0))
    self.flat_ray_sensor_name: str = str(params.get("flat_ray_sensor_name", "terrain_scan"))
    self.flat_height_tol: float = float(params.get("flat_height_tol", 0.04))
    if (
      self.flat_threshold_s is not None
      and self.flat_max_air_time_s is not None
      and self.flat_max_air_time_s < self.flat_threshold_s
    ):
      raise ValueError("flat_max_air_time_s must be >= flat_threshold_s.")
    self._use_flat_adapt: bool = (
      self.flat_threshold_s is not None
      or self.flat_max_air_time_s is not None
      or self.flat_overshoot_weight is not None
      or self.flat_scale != 1.0
    )
    self.force_threshold: float = float(params.get("force_threshold", 1.0))
    self._air_time = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._prev_raw_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._has_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._air_time[env_ids] = 0.0
    self._prev_raw_contact[env_ids] = False
    self._has_prev[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    contact_filt = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    first_contact = (self._air_time > 0.0) & contact_filt & self._has_prev.unsqueeze(-1)
    # Increment air time before touchdown scoring so the 1-step contact_filt delay is compensated.
    self._air_time = self._air_time + env.step_dt
    eff_thresh: torch.Tensor | float = self.threshold_s
    eff_max: torch.Tensor | float = self.max_air_time_s
    eff_over_w: torch.Tensor | float = self.overshoot_weight
    eff_scale: torch.Tensor | float = 1.0
    if self._use_flat_adapt:
      is_flat = _is_flat_terrain(env, self.flat_ray_sensor_name, self.flat_height_tol)
      if is_flat is not None:
        is_flat_col = is_flat.unsqueeze(-1)
        if self.flat_threshold_s is not None:
          eff_thresh = torch.where(
            is_flat_col,
            torch.full_like(self._air_time, self.flat_threshold_s),
            torch.full_like(self._air_time, self.threshold_s),
          )
        if self.flat_max_air_time_s is not None:
          eff_max = torch.where(
            is_flat_col,
            torch.full_like(self._air_time, self.flat_max_air_time_s),
            torch.full_like(self._air_time, self.max_air_time_s),
          )
        if self.flat_overshoot_weight is not None:
          eff_over_w = torch.where(
            is_flat_col,
            torch.full_like(self._air_time, self.flat_overshoot_weight),
            torch.full_like(self._air_time, self.overshoot_weight),
          )
        if self.flat_scale != 1.0:
          eff_scale = torch.where(
            is_flat_col,
            torch.full_like(self._air_time, self.flat_scale),
            torch.ones_like(self._air_time),
          )
    shortfall = torch.clamp(eff_thresh - self._air_time, min=0.0)
    overshoot = torch.clamp(self._air_time - eff_max, min=0.0)
    penalty = eff_scale * (shortfall + eff_over_w * overshoot)
    val = torch.sum(penalty * first_contact.float(), dim=-1)
    if self.command_name is not None:
      cmd = env.command_manager.get_command(self.command_name)
      assert cmd is not None
      is_moving = (torch.norm(cmd, dim=-1) >= self.u_s).float()
      val = val * is_moving
    self._air_time = torch.where(contact_filt, torch.zeros_like(self._air_time), self._air_time)
    self._has_prev.fill_(True)
    return val / env.step_dt


def foot_slip_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
  force_threshold: float = 5.0,
  yaw_weight: float = 0.20,
  asset_cfg: SceneEntityCfg = _FEET_BODY_CFG,
) -> torch.Tensor:
  """3D foot linear + yaw-spin slip speed when contact force ||F^f|| > 5 N (Table I + G1 yaw)."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = _resolve_entity_ids(
    asset, asset_cfg, "body", ("left_ankle_roll_link", "right_ankle_roll_link")
  )
  vel_xyz = asset.data.body_link_lin_vel_w[:, body_ids, :3]  # [B, 2, 3]
  speed = torch.norm(vel_xyz, dim=-1)
  if yaw_weight > 0.0:
    ang_vel_z = asset.data.body_link_ang_vel_w[:, body_ids, 2]
    speed = speed + yaw_weight * torch.abs(ang_vel_z)
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  in_contact = torch.norm(force, dim=-1) > force_threshold
  return torch.sum(in_contact.float() * speed, dim=-1)


class FootImpactAccReward(ManagerTermBase):
  """Vertical foot impact acceleration penalty sum_f [|vdot_z^f| - a_0]_+ (Table I)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.a_0: float = float(params.get("a_0", 25.0))
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.force_threshold: float = float(params.get("force_threshold", 1.0))
    self.robot: Entity = env.scene["robot"]
    ids, _ = self.robot.find_bodies(
      ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
    )
    self.body_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
    self._prev_vz = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._has_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_vz[env_ids] = 0.0
    self._has_prev[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    vz = self.robot.data.body_link_lin_vel_w[:, self.body_ids, 2]
    acc_z = (vz - self._prev_vz) / env.step_dt
    acc_z = torch.where(self._has_prev.unsqueeze(-1), acc_z, torch.zeros_like(acc_z))
    self._prev_vz.copy_(vz)
    self._has_prev.fill_(True)

    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    in_contact = foot_vertical_contact_mask(force, self.force_threshold)
    excess = torch.clamp(torch.abs(acc_z) - self.a_0, min=0.0)
    return torch.sum(in_contact.float() * excess, dim=-1)


class FootImpactVelReward(ManagerTermBase):
  """Vertical foot impact velocity penalty using pre-impact |v_{z,t-1}| at touchdown (Table I).

  Because MuJoCo resolves contact impulses within the substep before rewards run,
  post-impact |v_z| during contact is near zero. Evaluating max(|v_{z,t-1}|, |v_{z,t}|)
  on touchdown (|F_z| > force_threshold) captures the actual landing speed without
  penalizing upward swing clearance over stairs and platforms.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.v_0: float = float(params.get("v_0", 0.5))
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.force_threshold: float = float(params.get("force_threshold", 1.0))
    self.robot: Entity = env.scene["robot"]
    ids, _ = self.robot.find_bodies(
      ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
    )
    self.body_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
    self._prev_vz = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._prev_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._has_prev = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_vz[env_ids] = 0.0
    self._prev_contact[env_ids] = False
    self._has_prev[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    vz = self.robot.data.body_link_lin_vel_w[:, self.body_ids, 2]
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    in_contact = foot_vertical_contact_mask(force, self.force_threshold)
    touchdown = (~self._prev_contact) & in_contact & self._has_prev.unsqueeze(-1)
    impact_speed = torch.where(
      touchdown,
      torch.maximum(torch.abs(self._prev_vz), torch.abs(vz)),
      torch.abs(vz),
    )
    self._prev_vz.copy_(vz)
    self._prev_contact.copy_(in_contact)
    self._has_prev.fill_(True)
    excess = torch.clamp(impact_speed - self.v_0, min=0.0)
    # Touchdown impact is a 1-step impulse (divided by env.step_dt for dt-invariance under
    # scale_rewards_by_dt=True); sustained contact remains a continuous rate.
    per_foot = torch.where(touchdown, excess / env.step_dt, in_contact.float() * excess)
    return torch.sum(per_foot, dim=-1)


def dof_pos_limits(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _LOWER_CFG,
) -> torch.Tensor:
  """Sum of soft joint position limit violations (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", LOWER_BODY_JOINT_NAMES)
  q = asset.data.joint_pos[:, jnt_ids]
  limits = asset.data.soft_joint_pos_limits[:, jnt_ids]
  out_low = torch.clamp(limits[:, :, 0] - q, min=0.0)
  out_high = torch.clamp(q - limits[:, :, 1], min=0.0)
  return torch.sum(out_low + out_high, dim=-1)


def dof_vel_limits(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _LOWER_CFG,
) -> torch.Tensor:
  """Sum of joint velocity limit violations using g1_model.json limits (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", LOWER_BODY_JOINT_NAMES)
  device = torch.device(env.device)
  if device not in _LOWER_VEL_MAX_CACHE:
    name_to_idx = {name: i for i, name in enumerate(ALL_JOINT_NAMES)}
    _LOWER_VEL_MAX_CACHE[device] = torch.tensor(
      [G1_MODEL["joint_velocity_limits"][name_to_idx[n]] for n in LOWER_BODY_JOINT_NAMES],
      dtype=torch.float32,
      device=device,
    )
  lower_vel_max = _LOWER_VEL_MAX_CACHE[device]
  qd = asset.data.joint_vel[:, jnt_ids]
  return torch.sum(torch.clamp(torch.abs(qd) - lower_vel_max, min=0.0), dim=-1)


def hip_pos_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _HIP_XZ_CFG,
) -> torch.Tensor:
  """Hip roll/yaw deviation from nominal standing pose (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", HIP_XZ_JOINT_NAMES)
  q0 = asset.data.default_joint_pos
  assert q0 is not None
  diff = asset.data.joint_pos[:, jnt_ids] - q0[:, jnt_ids]
  return torch.sum(diff * diff, dim=-1)


def hip_yaw_straight_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  deadband_rad: float = 0.12,
  max_cmd_wz: float = 0.2,
  asset_cfg: SceneEntityCfg = _HIP_YAW_CFG,
) -> torch.Tensor:
  """Deadband hip-yaw penalty during straight walking/standing to prevent duck-footed splay.

  Allows natural slight toe-out/toe-in up to ``deadband_rad`` (~7 deg) and turns off
  during turning commands (``|wz_cmd| >= max_cmd_wz``).
  """
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(
    asset, asset_cfg, "joint", ("left_hip_yaw_joint", "right_hip_yaw_joint")
  )
  q_yaw = asset.data.joint_pos[:, jnt_ids]
  excess = torch.clamp(torch.abs(q_yaw) - deadband_rad, min=0.0)
  pen = torch.sum(excess * excess, dim=-1)
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  is_straight = (torch.abs(cmd[:, 2]) < max_cmd_wz).float()
  return is_straight * pen


class VariablePosturePenalty(ManagerTermBase):
  """Bounded three-mode posture deviation cost: 1 - exp(-mean((q - q_ref)^2 / std^2)).

  Applies per-joint tolerances (and optional per-regime reference poses) over the
  controlled lower-body joints across three regimes:
  - ``standing`` (``||u_cmd|| < u_s``): tight hold around ``target_pos_standing``
    (defaulting to ``default_joint_pos``).
  - ``flat`` (moving on verified flat terrain via ``terrain_scan``): holistic flat-gait
    posture prior around ``target_pos_flat`` covering straight walking, curved walking,
    and in-place turning.
  - ``rough`` (moving on obstacles, ``~is_flat``): wide sagittal/roll tolerances around
    ``target_pos_rough`` with gentle ``hip_yaw`` regularization so obstacle agility is
    preserved while obstacle cost stays strictly lower than flat cost (no pad-lingering).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.asset_cfg: SceneEntityCfg = params.get("asset_cfg", _LOWER_CFG)
    self.command_name: str = str(params.get("command_name", "twist"))
    self.u_s: float = float(params.get("u_s", 0.1))
    self.ray_sensor_name: str | None = params.get("ray_sensor_name", "terrain_scan")
    self.flat_height_tol: float = float(params.get("flat_height_tol", 0.04))

    self.robot: Entity = env.scene[self.asset_cfg.name]
    joint_query = self.asset_cfg.joint_names if self.asset_cfg.joint_names else LOWER_BODY_JOINT_NAMES
    jnt_ids, jnt_names = self.robot.find_joints(joint_query, preserve_order=True)
    if not jnt_ids:
      raise ValueError(f"VariablePosturePenalty matched no joints for {joint_query!r}.")
    self.joint_ids = torch.tensor(jnt_ids, dtype=torch.long, device=self.device)
    self.joint_names: tuple[str, ...] = tuple(jnt_names)

    self.inv_var_standing = self._resolve_inv_var(params["std_standing"], "std_standing")
    self.inv_var_flat = self._resolve_inv_var(params["std_flat"], "std_flat")
    self.inv_var_rough = self._resolve_inv_var(params["std_rough"], "std_rough")

    self.target_pos_standing = self._resolve_target_pos(
      params.get("target_pos_standing"), "target_pos_standing"
    )
    self.target_pos_flat = self._resolve_target_pos(
      params.get("target_pos_flat"), "target_pos_flat"
    )
    self.target_pos_rough = self._resolve_target_pos(
      params.get("target_pos_rough"), "target_pos_rough"
    )

  def _resolve_inv_var(self, std_map: dict[str, float], label: str) -> torch.Tensor:
    indices, _, values = resolve_matching_names_values(
      data=std_map,
      list_of_strings=self.joint_names,
      preserve_order=False,
    )
    if len(indices) != len(self.joint_names):
      matched = {self.joint_names[i] for i in indices}
      missing = [n for n in self.joint_names if n not in matched]
      raise ValueError(f"{label} did not cover all posture joints; missing: {missing}")
    stds = torch.tensor(values, dtype=torch.float32, device=self.device)
    if not bool((stds > 0.0).all()):
      raise ValueError(f"{label} values must be strictly positive, got {values}")
    return 1.0 / torch.square(stds)

  def _resolve_target_pos(
    self, pos_map: dict[str, float] | None, label: str
  ) -> torch.Tensor | None:
    if pos_map is None:
      return None
    indices, _, values = resolve_matching_names_values(
      data=pos_map,
      list_of_strings=self.joint_names,
      preserve_order=False,
    )
    if len(indices) != len(self.joint_names):
      matched = {self.joint_names[i] for i in indices}
      missing = [n for n in self.joint_names if n not in matched]
      raise ValueError(f"{label} did not cover all posture joints; missing: {missing}")
    return torch.tensor(values, dtype=torch.float32, device=self.device)

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    q = self.robot.data.joint_pos[:, self.joint_ids]
    q0 = self.robot.data.default_joint_pos
    assert q0 is not None
    q0_sub = q0[:, self.joint_ids]

    cmd = env.command_manager.get_command(self.command_name)
    assert cmd is not None
    is_standing = torch.norm(cmd, dim=-1) < self.u_s

    is_flat = (
      _is_flat_terrain(env, self.ray_sensor_name, self.flat_height_tol)
      if self.ray_sensor_name is not None
      else None
    )
    if is_flat is None:
      is_flat = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    ref_standing = (
      self.target_pos_standing.unsqueeze(0)
      if self.target_pos_standing is not None
      else q0_sub
    )
    ref_flat = (
      self.target_pos_flat.unsqueeze(0) if self.target_pos_flat is not None else q0_sub
    )
    ref_rough = (
      self.target_pos_rough.unsqueeze(0) if self.target_pos_rough is not None else q0_sub
    )
    q_ref = torch.where(
      is_standing.unsqueeze(-1),
      ref_standing,
      torch.where(is_flat.unsqueeze(-1), ref_flat, ref_rough),
    )
    err_sq = torch.square(q - q_ref)

    inv_var = torch.where(
      is_standing.unsqueeze(-1),
      self.inv_var_standing,
      torch.where(is_flat.unsqueeze(-1), self.inv_var_flat, self.inv_var_rough),
    )
    mean_norm_sq = torch.mean(err_sq * inv_var, dim=-1)
    return 1.0 - torch.exp(-mean_norm_sq)


class SameStepPenalty(ManagerTermBase):
  """dt-compensated touchdown penalty when a landing foot fails to overtake the stance foot.

  Penalizes same-step stair climbing/descending (both feet landing side-by-side on the
  same tread) during forward walking (``v_x_cmd >= min_cmd_vx``) while leaving normal
  alternating strides (overtake ``>= min_overtake_m``), standing, and in-place turning
  unaffected.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.command_name: str = str(params.get("command_name", "twist"))
    self.min_overtake_m: float = float(params.get("min_overtake_m", 0.12))
    self.stair_min_overtake_m: float = float(params.get("stair_min_overtake_m", 0.20))
    self.stair_elev_thresh_m: float = float(params.get("stair_elev_thresh_m", 0.04))
    self.min_cmd_vx: float = float(params.get("min_cmd_vx", 0.3))
    self.max_cmd_wz: float = float(params.get("max_cmd_wz", 0.3))
    self.min_air_time_s: float = float(params.get("min_air_time_s", 0.10))
    self.force_threshold: float = float(params.get("force_threshold", 5.0))

    self.robot: Entity = env.scene["robot"]
    site_ids, _ = self.robot.find_sites(
      ("left_foot_center", "right_foot_center"), preserve_order=True
    )
    self.foot_site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)
    self._prev_raw_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._prev_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._air_time = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_td_pos = torch.zeros(self.num_envs, 2, 3, dtype=torch.float32, device=self.device)
    self._has_ever_contacted = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False
    self._prev_contact[env_ids] = False
    self._air_time[env_ids] = 0.0
    self._last_td_pos[env_ids] = 0.0
    self._has_ever_contacted[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    touchdown = ~self._prev_contact & in_contact
    self._air_time = self._air_time + env.step_dt

    foot_pos_w = self.robot.data.site_pos_w[:, self.foot_site_ids]  # [B, 2, 3]

    penalty = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    if torch.any(touchdown):
      td_env, td_foot = torch.where(touchdown)
      other_foot = 1 - td_foot
      other_in_contact = in_contact[td_env, other_foot]
      air_ok = self._air_time[td_env, td_foot] >= (self.min_air_time_s - 1e-6)
      ever_ok = self._has_ever_contacted[td_env, td_foot] & self._has_ever_contacted[
        td_env, other_foot
      ]

      cmd = env.command_manager.get_command(self.command_name)
      assert cmd is not None
      fwd_cmd_ok = cmd[td_env, 0] >= self.min_cmd_vx

      # Use current stance position when the other foot is planted (catching double-support
      # and simultaneous bunny-hops), or fall back to its last landed foothold when airborne
      # (blocking 20 ms pre-touchdown hop-swap evasion).
      other_ref_pos = torch.where(
        other_in_contact.unsqueeze(-1),
        foot_pos_w[td_env, other_foot],
        self._last_td_pos[td_env, other_foot],
      )
      delta_xy = foot_pos_w[td_env, td_foot, :2] - other_ref_pos[:, :2]
      qw, qx, qy, qz = self.robot.data.root_link_quat_w[td_env].unbind(dim=-1)
      fwd_xy = torch.stack(
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)], dim=-1
      )
      fwd_xy = fwd_xy / fwd_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
      overtake = (delta_xy * fwd_xy).sum(dim=-1)

      # When a foot climbs up (> stair_elev_thresh_m) yet lands at the same elevation as
      # the other foot's reference foothold, require stair_min_overtake_m (0.20 m) so
      # staggering on a 30 cm tread cannot bypass the penalty, without affecting flat/gap/down.
      td_z = foot_pos_w[td_env, td_foot, 2]
      own_prev_z = self._last_td_pos[td_env, td_foot, 2]
      other_ref_z = other_ref_pos[:, 2]
      climbed_same_elev = ((td_z - own_prev_z) > self.stair_elev_thresh_m) & (
        torch.abs(td_z - other_ref_z) < self.stair_elev_thresh_m
      )
      req_overtake = torch.where(
        climbed_same_elev,
        torch.full_like(overtake, self.stair_min_overtake_m),
        torch.full_like(overtake, self.min_overtake_m),
      )

      shortfall = torch.clamp((req_overtake - overtake) / req_overtake, min=0.0, max=1.0)
      # Exempt inner-foot landings during sharp curved turns (|wz_cmd| >= max_cmd_wz) on
      # non-climbing steps, while always keeping climb-up same-step enforcement active.
      wz_ok = climbed_same_elev | (torch.abs(cmd[td_env, 2]) < self.max_cmd_wz)
      active = air_ok & ever_ok & fwd_cmd_ok & wz_ok
      td_pen = torch.where(active, shortfall, torch.zeros_like(shortfall))
      penalty.index_add_(0, td_env, td_pen)
      self._last_td_pos[td_env, td_foot] = foot_pos_w[td_env, td_foot]

    first_contact = in_contact & ~self._has_ever_contacted
    if torch.any(first_contact):
      self._last_td_pos = torch.where(first_contact.unsqueeze(-1), foot_pos_w, self._last_td_pos)
    self._has_ever_contacted |= in_contact
    self._air_time = torch.where(in_contact, torch.zeros_like(self._air_time), self._air_time)
    self._prev_contact.copy_(in_contact)
    return penalty / env.step_dt


class FlatGaitSymmetryPenalty(ManagerTermBase):
  """dt-compensated touchdown penalty for left-right swing asymmetry during flat straight walking.

  Tracks each foot's peak knee flexion, hip-pitch and ankle-pitch swing extrema (min and
  max joint angle within the swing), and swing air time during single-leg swings and, on flat
  straight-walking touchdowns (``is_flat``, ``vx_cmd >= min_cmd_vx``,
  ``|wz_cmd| < max_cmd_wz``), penalizes excess left-right difference past small natural
  deadbands. Resets swing memory whenever the robot enters an obstacle (``~is_flat``) or
  turns so stairs, gaps, platforms, and obstacle-exit transition steps are 100% exempt.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(env)
    params = cfg.params
    self.sensor_name: str = str(params.get("sensor_name", "feet_ground_contact"))
    self.ray_sensor_name: str = str(params.get("ray_sensor_name", "terrain_scan"))
    self.command_name: str = str(params.get("command_name", "twist"))
    self.flat_height_tol: float = float(params.get("flat_height_tol", 0.04))
    self.min_cmd_vx: float = float(params.get("min_cmd_vx", 0.3))
    self.max_cmd_wz: float = float(params.get("max_cmd_wz", 0.2))
    self.min_air_time_s: float = float(params.get("min_air_time_s", 0.15))
    self.knee_deadband_rad: float = float(params.get("knee_deadband_rad", 0.05))
    self.hip_deadband_rad: float = float(params.get("hip_deadband_rad", 0.05))
    self.ankle_deadband_rad: float = float(params.get("ankle_deadband_rad", 0.05))
    self.air_deadband_s: float = float(params.get("air_deadband_s", 0.03))
    self.air_weight: float = float(params.get("air_weight", 2.0))
    self.force_threshold: float = float(params.get("force_threshold", 5.0))

    self.robot: Entity = env.scene["robot"]
    knee_ids, _ = self.robot.find_joints(
      ("left_knee_joint", "right_knee_joint"), preserve_order=True
    )
    hip_ids, _ = self.robot.find_joints(
      ("left_hip_pitch_joint", "right_hip_pitch_joint"), preserve_order=True
    )
    ankle_ids, _ = self.robot.find_joints(
      ("left_ankle_pitch_joint", "right_ankle_pitch_joint"), preserve_order=True
    )
    self.knee_joint_ids = torch.tensor(knee_ids, dtype=torch.long, device=self.device)
    self.hip_pitch_joint_ids = torch.tensor(hip_ids, dtype=torch.long, device=self.device)
    self.ankle_pitch_joint_ids = torch.tensor(ankle_ids, dtype=torch.long, device=self.device)
    self._prev_raw_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._prev_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._in_swing = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
    self._air_time = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._cur_peak_knee = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._cur_hip_min = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._cur_hip_max = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._cur_ankle_min = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._cur_ankle_max = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_peak_knee = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_hip_min = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_hip_max = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_ankle_min = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_ankle_max = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._last_air_time = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
    self._has_flat_swing = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False
    self._prev_contact[env_ids] = False
    self._in_swing[env_ids] = False
    self._air_time[env_ids] = 0.0
    self._cur_peak_knee[env_ids] = 0.0
    self._cur_hip_min[env_ids] = 0.0
    self._cur_hip_max[env_ids] = 0.0
    self._cur_ankle_min[env_ids] = 0.0
    self._cur_ankle_max[env_ids] = 0.0
    self._last_peak_knee[env_ids] = 0.0
    self._last_hip_min[env_ids] = 0.0
    self._last_hip_max[env_ids] = 0.0
    self._last_ankle_min[env_ids] = 0.0
    self._last_ankle_max[env_ids] = 0.0
    self._last_air_time[env_ids] = 0.0
    self._has_flat_swing[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    sensor: ContactSensor = env.scene[self.sensor_name]
    force = sensor.data.force
    assert force is not None
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    touchdown = ~self._prev_contact & in_contact
    self._air_time = self._air_time + env.step_dt

    swing_mask = ~in_contact
    knee_q = self.robot.data.joint_pos[:, self.knee_joint_ids]  # [B, 2]
    hip_q = self.robot.data.joint_pos[:, self.hip_pitch_joint_ids]  # [B, 2]
    ankle_q = self.robot.data.joint_pos[:, self.ankle_pitch_joint_ids]  # [B, 2]
    self._cur_peak_knee = torch.where(
      swing_mask,
      torch.maximum(self._cur_peak_knee, knee_q),
      self._cur_peak_knee,
    )
    first_swing_step = swing_mask & (~self._in_swing)
    cont_swing_step = swing_mask & self._in_swing
    self._cur_hip_min = torch.where(
      first_swing_step,
      hip_q,
      torch.where(cont_swing_step, torch.minimum(self._cur_hip_min, hip_q), self._cur_hip_min),
    )
    self._cur_hip_max = torch.where(
      first_swing_step,
      hip_q,
      torch.where(cont_swing_step, torch.maximum(self._cur_hip_max, hip_q), self._cur_hip_max),
    )
    self._cur_ankle_min = torch.where(
      first_swing_step,
      ankle_q,
      torch.where(
        cont_swing_step, torch.minimum(self._cur_ankle_min, ankle_q), self._cur_ankle_min
      ),
    )
    self._cur_ankle_max = torch.where(
      first_swing_step,
      ankle_q,
      torch.where(
        cont_swing_step, torch.maximum(self._cur_ankle_max, ankle_q), self._cur_ankle_max
      ),
    )

    cmd = env.command_manager.get_command(self.command_name)
    assert cmd is not None
    is_straight_fwd = (cmd[:, 0] >= self.min_cmd_vx) & (torch.abs(cmd[:, 2]) < self.max_cmd_wz)
    is_flat = _is_flat_terrain(env, self.ray_sensor_name, self.flat_height_tol)
    if is_flat is None:
      is_flat = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    flat_walk = is_flat & is_straight_fwd

    # Clear swing history when on obstacles or turning so obstacle-exit steps are never
    # compared against prior stair/gap/platform swings.
    self._has_flat_swing = self._has_flat_swing & flat_walk.unsqueeze(-1)

    penalty = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
    if torch.any(touchdown):
      td_env, td_foot = torch.where(touchdown)
      other_foot = 1 - td_foot
      air_val = self._air_time[td_env, td_foot]
      peak_val = self._cur_peak_knee[td_env, td_foot]
      hip_min_val = self._cur_hip_min[td_env, td_foot]
      hip_max_val = self._cur_hip_max[td_env, td_foot]
      ankle_min_val = self._cur_ankle_min[td_env, td_foot]
      ankle_max_val = self._cur_ankle_max[td_env, td_foot]
      valid_td = flat_walk[td_env] & (air_val >= (self.min_air_time_s - 1e-6))

      # Compare against the other foot's last flat swing if available.
      both_ready = valid_td & self._has_flat_swing[td_env, other_foot]
      knee_diff = torch.clamp(
        torch.abs(peak_val - self._last_peak_knee[td_env, other_foot]) - self.knee_deadband_rad,
        min=0.0,
      )
      hip_min_diff = torch.clamp(
        torch.abs(hip_min_val - self._last_hip_min[td_env, other_foot]) - self.hip_deadband_rad,
        min=0.0,
      )
      hip_max_diff = torch.clamp(
        torch.abs(hip_max_val - self._last_hip_max[td_env, other_foot]) - self.hip_deadband_rad,
        min=0.0,
      )
      hip_diff = 0.5 * (hip_min_diff + hip_max_diff)
      ankle_min_diff = torch.clamp(
        torch.abs(ankle_min_val - self._last_ankle_min[td_env, other_foot])
        - self.ankle_deadband_rad,
        min=0.0,
      )
      ankle_max_diff = torch.clamp(
        torch.abs(ankle_max_val - self._last_ankle_max[td_env, other_foot])
        - self.ankle_deadband_rad,
        min=0.0,
      )
      ankle_diff = 0.5 * (ankle_min_diff + ankle_max_diff)
      air_diff = torch.clamp(
        torch.abs(air_val - self._last_air_time[td_env, other_foot]) - self.air_deadband_s,
        min=0.0,
      )
      td_pen = torch.where(
        both_ready,
        knee_diff + hip_diff + ankle_diff + self.air_weight * air_diff,
        torch.zeros_like(knee_diff),
      )
      penalty.index_add_(0, td_env, td_pen)

      # Record this foot's flat swing stats for the next opposite-foot touchdown.
      if torch.any(valid_td):
        v_env = td_env[valid_td]
        v_foot = td_foot[valid_td]
        self._last_peak_knee[v_env, v_foot] = peak_val[valid_td]
        self._last_hip_min[v_env, v_foot] = hip_min_val[valid_td]
        self._last_hip_max[v_env, v_foot] = hip_max_val[valid_td]
        self._last_ankle_min[v_env, v_foot] = ankle_min_val[valid_td]
        self._last_ankle_max[v_env, v_foot] = ankle_max_val[valid_td]
        self._last_air_time[v_env, v_foot] = air_val[valid_td]
        self._has_flat_swing[v_env, v_foot] = True

    self._air_time = torch.where(in_contact, torch.zeros_like(self._air_time), self._air_time)
    self._cur_peak_knee = torch.where(
      in_contact, torch.zeros_like(self._cur_peak_knee), self._cur_peak_knee
    )
    self._cur_hip_min = torch.where(
      in_contact, torch.zeros_like(self._cur_hip_min), self._cur_hip_min
    )
    self._cur_hip_max = torch.where(
      in_contact, torch.zeros_like(self._cur_hip_max), self._cur_hip_max
    )
    self._cur_ankle_min = torch.where(
      in_contact, torch.zeros_like(self._cur_ankle_min), self._cur_ankle_min
    )
    self._cur_ankle_max = torch.where(
      in_contact, torch.zeros_like(self._cur_ankle_max), self._cur_ankle_max
    )
    self._in_swing.copy_(swing_mask)
    self._prev_contact.copy_(in_contact)
    return penalty / env.step_dt


def ankle_pos_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ANKLE_X_CFG,
) -> torch.Tensor:
  """Ankle roll deviation from nominal standing pose (Table I)."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = _resolve_entity_ids(asset, asset_cfg, "joint", ANKLE_X_JOINT_NAMES)
  q0 = asset.data.default_joint_pos
  assert q0 is not None
  diff = asset.data.joint_pos[:, jnt_ids] - q0[:, jnt_ids]
  return torch.sum(diff * diff, dim=-1)


def stumble_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str = "feet_ground_contact",
) -> torch.Tensor:
  """Indicator I(exists f: ||F_xy^f|| > 5 * |F_z^f| and ||F_xy^f|| > 1 N) (Table I)."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  f_xy = torch.norm(force[:, :, :2], dim=-1)
  f_z = torch.abs(force[:, :, 2])
  stumbled = torch.any((f_xy > 5.0 * f_z) & (f_xy > 1.0), dim=-1)
  return stumbled.float()


def fcqr_foothold_penalty(
  env: ManagerBasedRlEnv,
  ray_sensor_name: str = "foot_pointcloud",
  contact_sensor_name: str = "feet_ground_contact",
  edge_height_diff: float = 0.05,
  force_threshold: float = 5.0,
  foot_radius: float = 0.12,
  footprint_x_range: tuple[float, float] | None = None,
  footprint_y_range: tuple[float, float] | None = None,
  drop_only: bool = False,
) -> torch.Tensor:
  """BeamDojo-style Foot Contact Quality Reward (FCQR) baseline for Fig. 4 comparison.

  Penalizes contacting feet whose local downward ray samples within ``foot_radius``
  deviate sharply from the foot center height (overhanging or step-edge contacts).

  When ``footprint_x_range``/``footprint_y_range`` are given, the circular ``foot_radius``
  mask is replaced by the foot-yaw-frame sole rectangle (relative to the foot-center site).
  With ``drop_only=True``, only unsupported samples (terrain more than ``edge_height_diff``
  below the sole, or ray misses) count, so adjacent rising risers are not penalized.
  """
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  force = contact_sensor.data.force
  assert force is not None
  in_contact = foot_vertical_contact_mask(force, force_threshold)  # [B, 2]

  ray_sensor: RayCastSensor = env.scene[ray_sensor_name]
  n_rays = ray_sensor.num_rays_per_frame
  hits_z = ray_sensor.data.hit_pos_w[:, :, 2].view(env.num_envs, 2, n_rays)
  dists = ray_sensor.data.distances.view(env.num_envs, 2, n_rays)
  frame_z = ray_sensor.data.frame_pos_w[:, :, 2].unsqueeze(-1)  # [B, 2, 1]

  # Local near-foot points (miss rays treated as deep drop).
  rel_z = (frame_z - hits_z) if drop_only else torch.abs(hits_z - frame_z)
  dz = torch.where(
    dists >= 0.0,
    rel_z,
    torch.full_like(hits_z, edge_height_diff * 2.0),
  )
  local_offsets = getattr(ray_sensor, "_local_offsets", None)
  if local_offsets is not None:
    if footprint_x_range is not None and footprint_y_range is not None:
      ox, oy = local_offsets[:, 0], local_offsets[:, 1]
      foot_ray_mask = (
        (ox >= footprint_x_range[0] - 1e-4)
        & (ox <= footprint_x_range[1] + 1e-4)
        & (oy >= footprint_y_range[0] - 1e-4)
        & (oy <= footprint_y_range[1] + 1e-4)
      )
    else:
      foot_ray_mask = torch.linalg.norm(local_offsets[:, :2], dim=-1) <= (foot_radius + 1e-4)
    if bool(foot_ray_mask.any()):
      dz = dz[:, :, foot_ray_mask]
  bad_ratio = (dz > edge_height_diff).float().mean(dim=-1)  # [B, 2]
  return torch.sum(in_contact.float() * bad_ratio, dim=-1)
