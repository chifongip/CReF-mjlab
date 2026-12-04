"""15-DoF lower-body residual PD control with 14-DoF upper-body standing hold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from cref_mjlab.robots.g1 import (
  ALL_JOINT_NAMES,
  G1_MODEL,
  LOWER_BODY_JOINT_NAMES,
  UPPER_BODY_JOINT_NAMES,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class G1LowerBodyPdActionCfg(ActionTermCfg):
  """Residual PD action controlling 15 lower-body DoFs while holding 14 arm DoFs."""

  entity_name: str = "robot"
  action_clip: float = float(G1_MODEL["action_clip"])

  def build(self, env: ManagerBasedRlEnv) -> G1LowerBodyPdAction:
    return G1LowerBodyPdAction(self, env)


class G1LowerBodyPdAction(ActionTerm):
  """Physics-rate PD controller over all 29 G1 joints driven by 15 policy actions."""

  cfg: G1LowerBodyPdActionCfg

  def __init__(self, cfg: G1LowerBodyPdActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)

    all_ids, all_names = self._entity.find_joints(ALL_JOINT_NAMES, preserve_order=True)
    if tuple(all_names) != ALL_JOINT_NAMES:
      raise ValueError("G1LowerBodyPdAction requires all 29 G1 policy joints.")
    lower_ids, lower_names = self._entity.find_joints(
      LOWER_BODY_JOINT_NAMES, preserve_order=True
    )
    if tuple(lower_names) != LOWER_BODY_JOINT_NAMES:
      raise ValueError("G1LowerBodyPdAction requires all 15 lower-body joints.")
    upper_ids, upper_names = self._entity.find_joints(
      UPPER_BODY_JOINT_NAMES, preserve_order=True
    )
    if tuple(upper_names) != UPPER_BODY_JOINT_NAMES:
      raise ValueError("G1LowerBodyPdAction requires all 14 upper-body joints.")

    self.all_joint_ids = torch.tensor(all_ids, dtype=torch.long, device=self.device)
    self._all_joints_contiguous = (
      all_ids == list(range(len(all_ids))) and len(all_ids) == self._entity.num_joints
    )
    self._all_joint_selector: torch.Tensor | slice = (
      slice(None) if self._all_joints_contiguous else self.all_joint_ids
    )
    self.lower_joint_ids = torch.tensor(lower_ids, dtype=torch.long, device=self.device)
    self.upper_joint_ids = torch.tensor(upper_ids, dtype=torch.long, device=self.device)

    name_to_idx = {name: i for i, name in enumerate(ALL_JOINT_NAMES)}
    lower_model_idx = [name_to_idx[n] for n in LOWER_BODY_JOINT_NAMES]
    upper_model_idx = [name_to_idx[n] for n in UPPER_BODY_JOINT_NAMES]

    self.kp = torch.tensor(G1_MODEL["kp"], dtype=torch.float32, device=self.device)
    self.kd = torch.tensor(G1_MODEL["kd"], dtype=torch.float32, device=self.device)
    self.effort_limits = torch.tensor(
      G1_MODEL["effort_limits_nm"], dtype=torch.float32, device=self.device
    )
    self._neg_effort_limits = -self.effort_limits
    self.q0_all = torch.tensor(
      G1_MODEL["standing_joint_position_rad"], dtype=torch.float32, device=self.device
    )
    scale_all = torch.tensor(
      G1_MODEL["action_scale"], dtype=torch.float32, device=self.device
    )
    self.lower_scale = scale_all[lower_model_idx]
    self.lower_pos_in_all = torch.tensor(
      lower_model_idx, dtype=torch.long, device=self.device
    )
    self.upper_pos_in_all = torch.tensor(
      upper_model_idx, dtype=torch.long, device=self.device
    )

    self._raw_actions = torch.zeros(
      self.num_envs, len(LOWER_BODY_JOINT_NAMES), dtype=torch.float32, device=self.device
    )
    self.clipped_actions = torch.zeros_like(self._raw_actions)
    self.torques = torch.zeros(
      self.num_envs, len(ALL_JOINT_NAMES), dtype=torch.float32, device=self.device
    )
    self._target_pos_all = self.q0_all.unsqueeze(0).expand(self.num_envs, -1).clone()

  @property
  def action_dim(self) -> int:
    return len(LOWER_BODY_JOINT_NAMES)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions.copy_(actions)
    clip = self.cfg.action_clip
    self.clipped_actions.copy_(actions.clamp(-clip, clip))
    self._target_pos_all.copy_(self.q0_all.unsqueeze(0))
    self._target_pos_all[:, self.lower_pos_in_all] += (
      self.clipped_actions * self.lower_scale
    )

  def apply_actions(self) -> None:
    if self._all_joints_contiguous:
      q = self._entity.data.joint_pos
      qd = self._entity.data.joint_vel
    else:
      q = self._entity.data.joint_pos[:, self.all_joint_ids]
      qd = self._entity.data.joint_vel[:, self.all_joint_ids]
    torch.sub(self._target_pos_all, q, out=self.torques)
    self.torques.mul_(self.kp)
    self.torques.addcmul_(qd, self.kd, value=-1.0)
    self.torques.clamp_(min=self._neg_effort_limits, max=self.effort_limits)
    self._entity.set_joint_effort_target(
      self.torques, joint_ids=None if self._all_joints_contiguous else self.all_joint_ids
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._raw_actions[env_ids] = 0.0
    self.clipped_actions[env_ids] = 0.0
    self.torques[env_ids] = 0.0
    self._target_pos_all[env_ids] = self.q0_all
