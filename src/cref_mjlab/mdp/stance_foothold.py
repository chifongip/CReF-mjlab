"""Settled-stance foothold confirmation tracker for stair gait rewards and terminations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.entity import Entity


def foot_vertical_contact_mask(force: torch.Tensor, threshold: float) -> torch.Tensor:
  """Return [B, 2] boolean contact mask using |F_z| > threshold.

  MuJoCo ContactSensor with ``reduce="netforce"`` reports primary->terrain reaction
  forces whose vertical component is negative under downward gravity load.
  """
  return torch.abs(force[:, :, 2]) > threshold


@dataclass(frozen=True)
class ConfirmEvents:
  """Confirmed stance foothold events emitted on the current environment step."""

  env_ids: torch.Tensor
  foot_ids: torch.Tensor
  pos: torch.Tensor
  raw_site_pos: torch.Tensor
  own_prev_pos: torch.Tensor
  other_ref_pos: torch.Tensor
  air_time: torch.Tensor
  both_have_prev: torch.Tensor
  is_reconfirm: torch.Tensor


class StanceFootholdTracker:
  """Track per-foot contact, air time, and load-confirmed footholds.

  Confirms a foothold only when the foot carries signed upward vertical support load
  (``-F_z >= confirm_force_n``) and lies strictly inside a vertical support friction
  cone (``-F_z > vertical_force_ratio * ||F_xy||``, rejecting vertical-riser scrapes
  and kicks of any magnitude up to ``mu <= 1.2`` without allowing high-speed foot
  scuffing on horizontal treads to evade confirmation).

  Uses pitch-invariant front-sole elevation ``z_sole = min(z_center, z_toe)`` so
  toe-first pitched landings cannot inflate landing height, pauses ``air_time`` during
  unconfirmed pending contacts, and emits ``is_reconfirm=True`` events if an active
  confirmed foothold slips down by more than ``slip_reconfirm_thresh_m`` onto a lower
  tread.
  """

  def __init__(
    self,
    robot: Entity,
    num_envs: int,
    device: torch.device | str,
    *,
    force_threshold: float = 5.0,
    confirm_force_n: float = 100.0,
    vertical_force_ratio: float = 1.5,
    slip_reconfirm_thresh_m: float = 0.035,
    min_new_swing_air_time_s: float = 0.10,
    toe_offset_x_m: float = 0.092,
  ) -> None:
    self.robot = robot
    self.num_envs = num_envs
    self.device = device
    self.force_threshold = float(force_threshold)
    self.confirm_force_n = float(confirm_force_n)
    self.vertical_force_ratio = float(vertical_force_ratio)
    self.slip_reconfirm_thresh_m = float(slip_reconfirm_thresh_m)
    self.min_new_swing_air_time_s = float(min_new_swing_air_time_s)
    self.toe_offset_x_m = float(toe_offset_x_m)

    site_ids, site_names = self.robot.find_sites(
      ("left_foot_center", "right_foot_center"), preserve_order=True
    )
    if len(site_ids) != 2:
      raise ValueError(f"Expected 2 foot center sites, got {site_names}")
    self.foot_site_ids = torch.tensor(site_ids, dtype=torch.long, device=self.device)

    if hasattr(self.robot, "find_bodies"):
      body_ids, body_names = self.robot.find_bodies(
        ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
      )
      if len(body_ids) == 2:
        self.foot_body_ids: torch.Tensor | None = torch.tensor(
          body_ids, dtype=torch.long, device=self.device
        )
        self._max_foot_body_id = max(int(body_ids[0]), int(body_ids[1]))
      else:
        raise ValueError(f"Expected 2 ankle roll bodies, got {body_names}")
    else:
      self.foot_body_ids = None
      self._max_foot_body_id = -1

    self._prev_raw_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self._prev_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self.in_contact = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self.liftoff = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self.confirmed = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self.stride_reset_mask = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)

    self._air_time = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
    self._last_pos = torch.zeros(num_envs, 2, 3, dtype=torch.float32, device=device)
    self._has_confirmed = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)

    self._has_active_stride = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
    self._confirmed_z = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
    self._pre_stance_prev_pos = torch.zeros(
      num_envs, 2, 3, dtype=torch.float32, device=device
    )
    self._pre_stance_air_time = torch.zeros(
      num_envs, 2, dtype=torch.float32, device=device
    )
    self._pre_stance_both_had_prev = torch.zeros(
      num_envs, 2, dtype=torch.bool, device=device
    )

    self.raw_site_pos_w = torch.zeros(num_envs, 2, 3, dtype=torch.float32, device=device)
    self.sole_pos_w = torch.zeros(num_envs, 2, 3, dtype=torch.float32, device=device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._prev_raw_contact[env_ids] = False
    self._prev_contact[env_ids] = False
    self.in_contact[env_ids] = False
    self.liftoff[env_ids] = False
    self.confirmed[env_ids] = False
    self.stride_reset_mask[env_ids] = False
    self._air_time[env_ids] = 0.0
    self._last_pos[env_ids] = 0.0
    self._has_confirmed[env_ids] = False
    self._has_active_stride[env_ids] = False
    self._confirmed_z[env_ids] = 0.0
    self._pre_stance_prev_pos[env_ids] = 0.0
    self._pre_stance_air_time[env_ids] = 0.0
    self._pre_stance_both_had_prev[env_ids] = False

  def _compute_foot_kinematics(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return raw site pos [B, 2, 3] and front-sole-z adjusted pos [B, 2, 3]."""
    data = self.robot.data
    raw_site_pos = data.site_pos_w[:, self.foot_site_ids]  # [B, 2, 3]
    z_sole = raw_site_pos[..., 2]

    if self.foot_body_ids is not None:
      quat_all = getattr(data, "body_link_quat_w", None)
      if quat_all is not None and quat_all.shape[1] > self._max_foot_body_id:
        link_quat = quat_all[:, self.foot_body_ids]  # [B, 2, 4] (w, x, y, z)
        qw, qx, qy, qz = link_quat.unbind(dim=-1)
        r20 = 2.0 * (qx * qz - qw * qy)
        z_sole = z_sole + torch.clamp(self.toe_offset_x_m * r20, max=0.0)

    sole_pos = torch.stack(
      [raw_site_pos[..., 0], raw_site_pos[..., 1], z_sole], dim=-1
    )
    return raw_site_pos, sole_pos

  def update(self, force: torch.Tensor, step_dt: float) -> ConfirmEvents | None:
    """Advance contact/stance state by one control step and emit any confirm events."""
    raw_contact = foot_vertical_contact_mask(force, self.force_threshold)
    in_contact = raw_contact | self._prev_raw_contact
    self._prev_raw_contact.copy_(raw_contact)

    liftoff = self._prev_contact & (~in_contact)
    self.in_contact.copy_(in_contact)
    self.liftoff.copy_(liftoff)

    was_confirmed = self.confirmed.clone()
    self.confirmed &= ~liftoff

    # Compensate the 1-step 2-step-OR liftoff filter delay on liftoff from a confirmed
    # stance, accumulate on unconfirmed raw-airborne frames, and pause during pending
    # unconfirmed contacts.
    liftoff_from_confirmed = liftoff & was_confirmed
    cont_air = (~raw_contact) & (~self.confirmed) & (~liftoff_from_confirmed)
    self._air_time = torch.where(
      liftoff_from_confirmed,
      self._air_time + 2.0 * step_dt,
      torch.where(cont_air, self._air_time + step_dt, self._air_time),
    )

    # Clear active-stride slip-down state once a genuinely new swing (>= min_new_swing_air_time_s)
    # is underway.
    new_swing = (~self.confirmed) & (
      self._air_time >= (self.min_new_swing_air_time_s - 1e-6)
    )
    self.stride_reset_mask.copy_(new_swing)
    self._has_active_stride &= ~new_swing

    raw_site_pos, sole_pos = self._compute_foot_kinematics()
    self.raw_site_pos_w.copy_(raw_site_pos)
    self.sole_pos_w.copy_(sole_pos)
    z_sole = sole_pos[..., 2]

    f_xy = torch.linalg.norm(force[..., :2], dim=-1)
    f_z_up = -force[..., 2]
    support_ok = (f_z_up >= self.confirm_force_n) & (
      f_z_up > self.vertical_force_ratio * f_xy
    )
    planted_ok = in_contact & support_ok

    # Detect intra-stride slip-down (> slip_reconfirm_thresh_m drop from confirmed_z,
    # either while continuously in contact or after a < min_new_swing_air_time_s drop).
    slip_down = (
      planted_ok
      & self._has_active_stride
      & ((self._confirmed_z - z_sole) > self.slip_reconfirm_thresh_m)
    )
    init_confirm = planted_ok & (~self.confirmed) & (~slip_down)
    any_confirm = init_confirm | slip_down

    events: ConfirmEvents | None = None
    if torch.any(any_confirm):
      ev_env, ev_foot = torch.where(any_confirm)
      other_foot = 1 - ev_foot
      ev_is_reconfirm = slip_down[ev_env, ev_foot]

      # Reference position for the opposite foot: use its current sole-adjusted position
      # if it is currently in confirmed stance or confirming on this same step (catching
      # simultaneous two-foot bunny-hops), else its last confirmed foothold (blocking
      # pre-landing hop-swap unloads and unconfirmed riser brushes on the opposite foot).
      other_planted_now = (
        self.confirmed[ev_env, other_foot] | any_confirm[ev_env, other_foot]
      )
      other_ref = torch.where(
        other_planted_now.unsqueeze(-1),
        sole_pos[ev_env, other_foot],
        self._last_pos[ev_env, other_foot],
      )

      own_prev = torch.where(
        ev_is_reconfirm.unsqueeze(-1),
        self._pre_stance_prev_pos[ev_env, ev_foot],
        self._last_pos[ev_env, ev_foot],
      )
      ev_air = torch.where(
        ev_is_reconfirm,
        self._pre_stance_air_time[ev_env, ev_foot],
        self._air_time[ev_env, ev_foot],
      )
      init_both_prev = (
        self._has_confirmed[ev_env, ev_foot] & self._has_confirmed[ev_env, other_foot]
      )
      ev_both_prev = torch.where(
        ev_is_reconfirm,
        self._pre_stance_both_had_prev[ev_env, ev_foot],
        init_both_prev,
      )

      events = ConfirmEvents(
        env_ids=ev_env,
        foot_ids=ev_foot,
        pos=sole_pos[ev_env, ev_foot],
        raw_site_pos=raw_site_pos[ev_env, ev_foot],
        own_prev_pos=own_prev,
        other_ref_pos=other_ref,
        air_time=ev_air,
        both_have_prev=ev_both_prev,
        is_reconfirm=ev_is_reconfirm,
      )

      # Snapshot pre-stance baseline on genuine new-swing confirmations so subsequent
      # slip-downs within the same stride retain the true pre-stride foothold and air time.
      real_init = init_confirm & (
        self._air_time >= (self.min_new_swing_air_time_s - 1e-6)
      )
      if torch.any(real_init):
        ri_env, ri_foot = torch.where(real_init)
        ri_other = 1 - ri_foot
        self._pre_stance_prev_pos[ri_env, ri_foot] = self._last_pos[ri_env, ri_foot]
        self._pre_stance_air_time[ri_env, ri_foot] = self._air_time[ri_env, ri_foot]
        self._pre_stance_both_had_prev[ri_env, ri_foot] = (
          self._has_confirmed[ri_env, ri_foot] & self._has_confirmed[ri_env, ri_other]
        )
        self._has_active_stride[ri_env, ri_foot] = True

      update_conf_z = real_init | slip_down | (init_confirm & (~self._has_active_stride))
      self._confirmed_z = torch.where(update_conf_z, z_sole, self._confirmed_z)
      self._last_pos[ev_env, ev_foot] = sole_pos[ev_env, ev_foot]
      self._has_confirmed |= any_confirm
      self.confirmed |= any_confirm
      self._air_time = torch.where(
        any_confirm, torch.zeros_like(self._air_time), self._air_time
      )

    self._prev_contact.copy_(in_contact)
    return events
