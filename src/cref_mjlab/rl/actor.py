"""CReFActorModel compatible with rsl-rl-lib 5.5.2 (dual recurrent states + ONNX)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from cref_mjlab.rl.modules import (
  CrossModalAttention,
  DepthCompressor,
  DepthTokenizer,
  GatedResidualFusion,
  ProprioTokenizer,
  RecurrentFusion,
  ResidualMLPBlock,
  VelocityEstimator,
)

HiddenStateTuple = tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None


class _OnnxCReFActor(nn.Module):
  """Self-contained deterministic ONNX wrapper for CReFActorModel."""

  def __init__(self, model: CReFActorModel) -> None:
    super().__init__()
    self.model = model
    self.proprio_dim = model.proprio_dim
    self.depth_shape = model.depth_shape
    self.gru_hidden_dim = model.gru_hidden_dim
    self.est_hidden_dim = model.est_hidden_dim
    self.input_names = ["proprio", "depth", "h_gru", "h_est", "c_est"]
    self.output_names = ["actions", "h_gru_out", "h_est_out", "c_est_out"]

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    return (
      torch.zeros(1, self.proprio_dim),
      torch.zeros(1, *self.depth_shape),
      torch.zeros(1, 1, self.gru_hidden_dim),
      torch.zeros(1, 1, self.est_hidden_dim),
      torch.zeros(1, 1, self.est_hidden_dim),
    )

  def forward(
    self,
    proprio: torch.Tensor,
    depth: torch.Tensor,
    h_gru: torch.Tensor,
    h_est: torch.Tensor,
    c_est: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    latent, (h_gru_next, h_est_next, c_est_next), _, _ = self.model._forward_step_stateless(
      proprio=proprio,
      depth=depth,
      h_gru=h_gru,
      est_state=(h_est, c_est),
    )
    mlp_out = self.model.mlp(latent)
    if self.model.distribution is not None:
      actions = self.model.distribution.deterministic_output(mlp_out)
    else:
      actions = mlp_out
    return actions, h_gru_next, h_est_next, c_est_next


class CReFActorModel(MLPModel):
  """Single-stage depth-conditioned CReF policy + auxiliary velocity estimator."""

  is_recurrent: bool = True

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    proprio_obs_key: str = "proprio",
    depth_obs_key: str = "depth",
    token_dim: int = 64,
    num_heads: int = 4,
    depth_compressor_dim: int = 32,
    est_hidden_dim: int = 128,
    proprio_hidden_dim: int = 128,
    gru_hidden_dim: int = 256,
    detach_estimator: bool = True,
    ablation: Literal["full", "no_cross_attn", "no_grf", "no_highway_gate"] = "full",
  ) -> None:
    self.proprio_obs_key = proprio_obs_key
    self.depth_obs_key = depth_obs_key
    self.token_dim = token_dim
    self.latent_dim = 2 * token_dim
    self.est_hidden_dim = est_hidden_dim
    self.gru_hidden_dim = gru_hidden_dim
    self.detach_estimator = detach_estimator
    self.ablation = ablation

    depth_tensor = obs[depth_obs_key]
    if depth_tensor.ndim != 4:
      raise ValueError(
        f"Expected 4D depth obs [B, C, H, W], got {tuple(depth_tensor.shape)}"
      )
    self.depth_shape = tuple(depth_tensor.shape[1:])  # (C, H, W)
    c_in, h_in, w_in = self.depth_shape

    super().__init__(
      obs=obs,
      obs_groups=obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )
    self.proprio_dim = self.obs_dim

    # Visual & estimator branches.
    self.depth_tokenizer = DepthTokenizer(
      in_channels=c_in, token_dim=token_dim, height=h_in, width=w_in
    )
    self.depth_compressor = DepthCompressor(
      in_channels=c_in, out_dim=depth_compressor_dim
    )
    self.velocity_estimator = VelocityEstimator(
      proprio_dim=self.proprio_dim,
      depth_feat_dim=depth_compressor_dim,
      hidden_dim=est_hidden_dim,
    )
    self.proprio_tokenizer = ProprioTokenizer(
      proprio_dim=self.proprio_dim,
      hidden_dim=proprio_hidden_dim,
      token_dim=token_dim,
    )

    # Cross-modal attention (or mean-pool baseline for 'no_cross_attn').
    if ablation == "no_cross_attn":
      self.cross_attn = None
      self.depth_ln_ablation = nn.LayerNorm(token_dim)
    else:
      self.cross_attn = CrossModalAttention(token_dim=token_dim, num_heads=num_heads)
      self.depth_ln_ablation = None

    # Fusion block (GRF or matched ResidualMLP for 'no_grf').
    if ablation == "no_grf":
      self.fusion: nn.Module = ResidualMLPBlock(dim=2 * token_dim)
    else:
      self.fusion = GatedResidualFusion(dim=2 * token_dim)

    # Recurrent fusion (GRU + highway output gate unless 'no_highway_gate').
    self.recurrent_fusion = RecurrentFusion(
      feature_dim=2 * token_dim,
      gru_hidden_dim=gru_hidden_dim,
      use_highway_gate=(ablation != "no_highway_gate"),
    )

    # Persistent rollout recurrent hidden states: (h_gru, h_est, c_est), each [1, B, H].
    self._h_gru: torch.Tensor | None = None
    self._h_est: torch.Tensor | None = None
    self._c_est: torch.Tensor | None = None

    # Cached diagnostics for loss computation & analysis scripts.
    self.last_vel_pred: torch.Tensor | None = None
    self.last_highway_gate: torch.Tensor | None = None

  def _get_obs_dim(
    self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
  ) -> tuple[list[str], int]:
    """Use only 1D proprio group for MLPModel's obs_normalizer; depth is handled separately."""
    active = obs_groups[obs_set]
    if self.proprio_obs_key not in active or self.depth_obs_key not in active:
      raise ValueError(
        f"CReFActorModel requires '{self.proprio_obs_key}' and '{self.depth_obs_key}' "
        f"in obs_groups['{obs_set}'], got {active}"
      )
    proprio_shape = obs[self.proprio_obs_key].shape
    if len(proprio_shape) != 2:
      raise ValueError(
        f"Expected 2D proprio tensor [B, D], got {tuple(proprio_shape)}"
      )
    return [self.proprio_obs_key], int(proprio_shape[-1])

  def _get_latent_dim(self) -> int:
    return self.latent_dim

  def _fuse_multimodal(
    self, proprio_norm: torch.Tensor, depth: torch.Tensor, v_hat: torch.Tensor
  ) -> torch.Tensor:
    z_d = self.depth_tokenizer(depth)  # [M, N, d]
    v_in = v_hat.detach() if self.detach_estimator else v_hat
    e_p = self.proprio_tokenizer(proprio_norm, v_in)  # [M, d]
    if self.cross_attn is not None:
      x_t = self.cross_attn(e_p, z_d)
    else:
      assert self.depth_ln_ablation is not None
      e_d = self.depth_ln_ablation(z_d).mean(dim=1)
      x_t = torch.cat([e_p, e_d], dim=-1)
    return self.fusion(x_t)

  def _forward_step_stateless(
    self,
    proprio: torch.Tensor,
    depth: torch.Tensor,
    h_gru: torch.Tensor | None,
    est_state: tuple[torch.Tensor, torch.Tensor] | None,
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    proprio_norm = self.obs_normalizer(proprio)
    depth_feat = self.depth_compressor(depth)
    v_hat, (h_est_next, c_est_next) = self.velocity_estimator.forward_step(
      proprio_norm, depth_feat, est_state
    )
    f_t = self._fuse_multimodal(proprio_norm, depth, v_hat)
    y_t, h_gru_next, beta = self.recurrent_fusion.forward_step(f_t, h_gru)
    return y_t, (h_gru_next, h_est_next, c_est_next), v_hat, beta

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenStateTuple = None,
  ) -> torch.Tensor:
    proprio = obs[self.proprio_obs_key]
    depth = obs[self.depth_obs_key]

    if masks is None:
      # Rollout / inference mode: inputs [B, ...]
      est_state = (
        (self._h_est, self._c_est)
        if self._h_est is not None and self._c_est is not None
        else None
      )
      y_t, (h_gru_next, h_est_next, c_est_next), v_hat, beta = (
        self._forward_step_stateless(
          proprio=proprio,
          depth=depth,
          h_gru=self._h_gru,
          est_state=est_state,
        )
      )
      self._h_gru = h_gru_next
      self._h_est = h_est_next
      self._c_est = c_est_next
      self.last_vel_pred = v_hat
      self.last_highway_gate = beta
      return y_t

    # Batched PPO update mode: padded trajectories [T, N_traj, ...]
    if hidden_state is None:
      raise ValueError("Hidden states must be passed to CReFActorModel during PPO update.")
    h_gru_0, h_est_0, c_est_0 = hidden_state
    t_steps, n_traj = proprio.shape[0], proprio.shape[1]
    total_steps = t_steps * n_traj
    flat_mask = masks.reshape(-1)
    proprio_flat = proprio.reshape(total_steps, -1)
    depth_flat = depth.reshape(total_steps, *self.depth_shape)

    if bool(flat_mask.all()):
      proprio_norm = self.obs_normalizer(proprio_flat)
      depth_feat = self.depth_compressor(depth_flat)
      v_hat_seq = self.velocity_estimator.forward_sequence(
        proprio_norm.view(t_steps, n_traj, -1),
        depth_feat.view(t_steps, n_traj, -1),
        (h_est_0, c_est_0),
      )  # [T, N_traj, 3]
      f_seq = self._fuse_multimodal(
        proprio_norm, depth_flat, v_hat_seq.reshape(total_steps, 3)
      ).view(t_steps, n_traj, -1)
    else:
      # Encode only valid (unpadded) frames to avoid redundant CNN/attention activations.
      valid_idx = torch.nonzero(flat_mask, as_tuple=True)[0]
      proprio_valid = self.obs_normalizer(proprio_flat[valid_idx])
      depth_valid = depth_flat[valid_idx]
      depth_feat_valid = self.depth_compressor(depth_valid)

      proprio_padded = proprio_valid.new_zeros((total_steps, proprio_valid.shape[-1]))
      proprio_padded[valid_idx] = proprio_valid
      depth_feat_padded = depth_feat_valid.new_zeros(
        (total_steps, depth_feat_valid.shape[-1])
      )
      depth_feat_padded[valid_idx] = depth_feat_valid

      v_hat_seq = self.velocity_estimator.forward_sequence(
        proprio_padded.view(t_steps, n_traj, -1),
        depth_feat_padded.view(t_steps, n_traj, -1),
        (h_est_0, c_est_0),
      )  # [T, N_traj, 3]

      v_hat_valid = v_hat_seq.reshape(total_steps, 3)[valid_idx]
      f_valid = self._fuse_multimodal(proprio_valid, depth_valid, v_hat_valid)
      f_padded = f_valid.new_zeros((total_steps, f_valid.shape[-1]))
      f_padded[valid_idx] = f_valid
      f_seq = f_padded.view(t_steps, n_traj, -1)

    self.last_vel_pred = unpad_trajectories(v_hat_seq, masks)
    y_seq, beta_seq = self.recurrent_fusion.forward_sequence(f_seq, h_gru_0)
    self.last_highway_gate = unpad_trajectories(beta_seq, masks)
    return unpad_trajectories(y_seq, masks)

  def get_hidden_state(self) -> HiddenStateTuple:
    if self._h_gru is None or self._h_est is None or self._c_est is None:
      return None
    return (self._h_gru, self._h_est, self._c_est)

  def reset(
    self, dones: torch.Tensor | None = None, hidden_state: HiddenStateTuple = None
  ) -> None:
    if hidden_state is not None:
      self._h_gru, self._h_est, self._c_est = hidden_state
      return
    if dones is None:
      self._h_gru = None
      self._h_est = None
      self._c_est = None
      return
    mask = ~dones.bool().view(1, -1, 1)
    if self._h_gru is not None:
      self._h_gru = self._h_gru * mask
    if self._h_est is not None:
      self._h_est = self._h_est * mask
    if self._c_est is not None:
      self._c_est = self._c_est * mask

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    if dones is None:
      if self._h_gru is not None:
        self._h_gru = self._h_gru.detach()
      if self._h_est is not None:
        self._h_est = self._h_est.detach()
      if self._c_est is not None:
        self._c_est = self._c_est.detach()
      return
    d_mask = dones.bool().view(1, -1, 1)
    if self._h_gru is not None:
      self._h_gru = torch.where(
        d_mask, self._h_gru.detach(), self._h_gru
      )
    if self._h_est is not None:
      self._h_est = torch.where(
        d_mask, self._h_est.detach(), self._h_est
      )
    if self._c_est is not None:
      self._c_est = torch.where(
        d_mask, self._c_est.detach(), self._c_est
      )

  def as_onnx(self) -> nn.Module:
    return _OnnxCReFActor(self)
