"""CReFActorModel compatible with rsl-rl-lib 5.5.2 (dual recurrent states + ONNX)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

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
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    proprio_obs_key: str = "proprio",
    depth_obs_key: str = "depth",
    token_dim: int = 128,
    num_heads: int = 4,
    use_pos_embed: bool = True,
    depth_compressor_dim: int = 32,
    est_hidden_dim: int = 128,
    proprio_hidden_dim: int = 128,
    gru_hidden_dim: int = 256,
    detach_estimator: bool = True,
    terrain_recon_obs_key: str | None = "priv_terrain_scan",
    terrain_recon_hidden_dim: int = 256,
    ablation: Literal["full", "no_cross_attn", "no_grf", "no_highway_gate"] = "full",
  ) -> None:
    self.proprio_obs_key = proprio_obs_key
    self.depth_obs_key = depth_obs_key
    self.token_dim = token_dim
    self.latent_dim = 2 * token_dim
    self.use_pos_embed = use_pos_embed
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
      in_channels=c_in,
      token_dim=token_dim,
      height=h_in,
      width=w_in,
      use_pos_embed=use_pos_embed,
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

    # Training-only auxiliary terrain height-scan reconstruction head (PIE/START style):
    # gives dense 3D underfoot geometry supervision to Depth CNN + Cross-Attn + GRU
    # without affecting rollout or ONNX inference.
    if (
      terrain_recon_obs_key is not None
      and terrain_recon_obs_key in obs
      and terrain_recon_hidden_dim > 0
    ):
      self.terrain_recon_dim: int = int(obs[terrain_recon_obs_key].shape[-1])
      self.terrain_recon_head: nn.Module | None = nn.Sequential(
        nn.Linear(self.latent_dim, terrain_recon_hidden_dim),
        nn.ELU(),
        nn.Linear(terrain_recon_hidden_dim, self.terrain_recon_dim),
      )
    else:
      self.terrain_recon_dim = 0
      self.terrain_recon_head = None

    # Persistent rollout recurrent hidden states: (h_gru, h_est, c_est), each [1, B, H].
    self._h_gru: torch.Tensor | None = None
    self._h_est: torch.Tensor | None = None
    self._c_est: torch.Tensor | None = None

    # Cached diagnostics for loss computation & analysis scripts.
    self.last_vel_pred: torch.Tensor | None = None
    self.last_terrain_pred: torch.Tensor | None = None
    self.last_highway_gate: torch.Tensor | None = None

    # Inference-only rollout cache for repeated 20 Hz depth frames at 50 Hz control.
    self._rollout_depth: torch.Tensor | None = None
    self._rollout_df: torch.Tensor | None = None
    self._rollout_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    self._rollout_ed: torch.Tensor | None = None
    self._rollout_cache_valid: torch.Tensor | None = None
    self._rollout_cache_dtype: torch.dtype | None = None

  def to(self, *args, **kwargs):
    res = super().to(*args, **kwargs)
    self.invalidate_rollout_cache()
    # Keep 4D Conv2d weights in channels_last (NHWC) on CUDA for Ada/Ampere Tensor Cores.
    first_conv = self.depth_tokenizer.conv[0]
    if isinstance(first_conv, nn.Conv2d) and first_conv.weight.is_cuda:
      self.depth_tokenizer.to(memory_format=torch.channels_last)
      self.depth_compressor.to(memory_format=torch.channels_last)
    return res

  def load_state_dict(
    self,
    state_dict: Mapping[str, Any],
    strict: bool = True,
    assign: bool = False,
  ):
    # Allow seamless cross-loading between checkpoints with and without the training-only
    # auxiliary terrain_recon_head while keeping strict checking on all policy weights.
    if strict:
      filtered = state_dict
      if self.terrain_recon_head is None:
        filtered = {k: v for k, v in state_dict.items() if not k.startswith("terrain_recon_head.")}
      res = super().load_state_dict(filtered, strict=False, assign=assign)
      bad_missing = [k for k in res.missing_keys if not k.startswith("terrain_recon_head.")]
      bad_unexpected = [k for k in res.unexpected_keys if not k.startswith("terrain_recon_head.")]
      if bad_missing or bad_unexpected:
        msgs = []
        if bad_missing:
          msgs.append(f"Missing key(s) in state_dict: {', '.join(repr(k) for k in bad_missing)}")
        if bad_unexpected:
          msgs.append(f"Unexpected key(s) in state_dict: {', '.join(repr(k) for k in bad_unexpected)}")
        raise RuntimeError(f"Error(s) in loading state_dict for {type(self).__name__}:\n\t" + "\n\t".join(msgs))
    else:
      res = super().load_state_dict(state_dict, strict=False, assign=assign)
    self.invalidate_rollout_cache()
    if assign:
      first_conv = self.depth_tokenizer.conv[0]
      if isinstance(first_conv, nn.Conv2d) and first_conv.weight.is_cuda:
        self.depth_tokenizer.to(memory_format=torch.channels_last)
        self.depth_compressor.to(memory_format=torch.channels_last)
    return res

  def invalidate_rollout_cache(self) -> None:
    """Clear inference-mode rollout depth feature cache (e.g. after weight updates)."""
    self._rollout_depth = None
    self._rollout_df = None
    self._rollout_kv = None
    self._rollout_ed = None
    self._rollout_cache_valid = None
    self._rollout_cache_dtype = None

  def _prepare_depth_for_conv(self, depth: torch.Tensor) -> torch.Tensor:
    if depth.is_cuda:
      return depth.contiguous(memory_format=torch.channels_last)
    return depth

  def _encode_depth_branch(
    self, depth: torch.Tensor
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | torch.Tensor]:
    """Run depth compressor, depth tokenizer, and depth-side attention projections."""
    depth_in = self._prepare_depth_for_conv(depth)
    depth_feat = self.depth_compressor(depth_in)
    z_d = self.depth_tokenizer(depth_in)  # [U, N, d]
    if self.cross_attn is not None:
      return depth_feat, self.cross_attn.project_kv(z_d)
    assert self.depth_ln_ablation is not None
    return depth_feat, self.depth_ln_ablation(z_d).mean(dim=1)

  def _fuse_with_preprojected(
    self,
    proprio_norm: torch.Tensor,
    v_hat: torch.Tensor,
    depth_proj: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    gather_idx: torch.Tensor | None = None,
  ) -> torch.Tensor:
    v_in = v_hat.detach() if self.detach_estimator else v_hat
    e_p = self.proprio_tokenizer(proprio_norm, v_in)  # [M, d]
    if self.cross_attn is not None:
      assert isinstance(depth_proj, tuple)
      k_u, v_u = depth_proj
      if gather_idx is not None:
        k, v = k_u[gather_idx], v_u[gather_idx]
      else:
        k, v = k_u, v_u
      x_t = self.cross_attn.attend_preprojected(e_p, k, v)
    else:
      assert isinstance(depth_proj, torch.Tensor)
      e_d = depth_proj[gather_idx] if gather_idx is not None else depth_proj
      x_t = torch.cat([e_p, e_d], dim=-1)
    return self.fusion(x_t)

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

  def _forward_step_stateless(
    self,
    proprio: torch.Tensor,
    depth: torch.Tensor,
    h_gru: torch.Tensor | None,
    est_state: tuple[torch.Tensor, torch.Tensor] | None,
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    proprio_norm = self.obs_normalizer(proprio)
    depth_feat, depth_proj = self._encode_depth_branch(depth)
    v_hat, (h_est_next, c_est_next) = self.velocity_estimator.forward_step(
      proprio_norm, depth_feat, est_state
    )
    f_t = self._fuse_with_preprojected(proprio_norm, v_hat, depth_proj)
    y_t, h_gru_next, beta = self.recurrent_fusion.forward_step(f_t, h_gru)
    return y_t, (h_gru_next, h_est_next, c_est_next), v_hat, beta

  def _encode_depth_rollout_cached(
    self, depth: torch.Tensor
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | torch.Tensor]:
    """Encode depth during inference-mode rollout, reusing features on unchanged frames."""
    batch_size = depth.shape[0]
    amp_dtype = (
      torch.get_autocast_dtype(depth.device.type)
      if torch.is_autocast_enabled(depth.device.type)
      else depth.dtype
    )
    cache_mismatch = (
      self._rollout_depth is None
      or self._rollout_df is None
      or self._rollout_cache_valid is None
      or self._rollout_depth.shape != depth.shape
      or self._rollout_depth.device != depth.device
      or self._rollout_cache_dtype != amp_dtype
    )
    if cache_mismatch:
      depth_feat, depth_proj = self._encode_depth_branch(depth)
      self._rollout_depth = depth.clone()
      self._rollout_df = depth_feat
      if isinstance(depth_proj, tuple):
        self._rollout_kv = depth_proj
        self._rollout_ed = None
      else:
        self._rollout_kv = None
        self._rollout_ed = depth_proj
      self._rollout_cache_valid = torch.ones(batch_size, dtype=torch.bool, device=depth.device)
      self._rollout_cache_dtype = amp_dtype
      return depth_feat, depth_proj

    assert self._rollout_depth is not None
    assert self._rollout_df is not None
    assert self._rollout_cache_valid is not None
    changed = ~self._rollout_cache_valid | (depth != self._rollout_depth).amax(dim=(-3, -2, -1))
    if bool(changed.all()):
      depth_feat, depth_proj = self._encode_depth_branch(depth)
      self._rollout_depth.copy_(depth)
      self._rollout_df = depth_feat
      if isinstance(depth_proj, tuple):
        self._rollout_kv = depth_proj
      else:
        self._rollout_ed = depth_proj
      self._rollout_cache_valid.fill_(True)
      return depth_feat, depth_proj

    if bool(changed.any()):
      depth_feat_new, depth_proj_new = self._encode_depth_branch(depth[changed])
      self._rollout_depth[changed] = depth[changed]
      self._rollout_df[changed] = depth_feat_new
      if isinstance(depth_proj_new, tuple):
        assert self._rollout_kv is not None
        self._rollout_kv[0][changed] = depth_proj_new[0]
        self._rollout_kv[1][changed] = depth_proj_new[1]
      else:
        assert self._rollout_ed is not None
        self._rollout_ed[changed] = depth_proj_new
      self._rollout_cache_valid[changed] = True

    depth_proj_out: tuple[torch.Tensor, torch.Tensor] | torch.Tensor = (
      self._rollout_kv if self._rollout_kv is not None else self._rollout_ed  # type: ignore[assignment]
    )
    return self._rollout_df, depth_proj_out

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
      if not torch.is_grad_enabled():
        proprio_norm = self.obs_normalizer(proprio)
        depth_feat, depth_proj = self._encode_depth_rollout_cached(depth)
        v_hat, (h_est_next, c_est_next) = self.velocity_estimator.forward_step(
          proprio_norm, depth_feat, est_state
        )
        f_t = self._fuse_with_preprojected(proprio_norm, v_hat, depth_proj)
        y_t, h_gru_next, beta = self.recurrent_fusion.forward_step(f_t, self._h_gru)
      else:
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
    self.invalidate_rollout_cache()
    if hidden_state is None:
      raise ValueError("Hidden states must be passed to CReFActorModel during PPO update.")
    h_gru_0, h_est_0, c_est_0 = hidden_state
    t_steps, n_traj = proprio.shape[0], proprio.shape[1]
    total_steps = t_steps * n_traj
    flat_mask = masks.reshape(-1)
    proprio_flat = proprio.reshape(total_steps, -1)
    depth_flat = depth.reshape(total_steps, *self.depth_shape)
    all_valid = bool(flat_mask.all())

    # Exact temporal deduplication: 20 Hz depth held across 50 Hz control steps repeats
    # identical frames along time. Encode CNNs and depth-side K/V projections only on
    # unique valid frames and gather back (exact forward output & exact summed gradients).
    is_new = masks.clone()
    if t_steps > 1:
      depth_changed = (depth[1:] != depth[:-1]).amax(dim=(-3, -2, -1))
      is_new[1:] = masks[1:] & (depth_changed | ~masks[:-1])

    is_new_nt = is_new.transpose(0, 1).reshape(-1)
    unique_idx_nt = torch.nonzero(is_new_nt, as_tuple=True)[0]
    num_unique = int(unique_idx_nt.shape[0])

    if all_valid:
      valid_idx: torch.Tensor | None = None
      proprio_valid = self.obs_normalizer(proprio_flat)
      num_valid = total_steps
    else:
      valid_idx = torch.nonzero(flat_mask, as_tuple=True)[0]
      proprio_valid = self.obs_normalizer(proprio_flat[valid_idx])
      num_valid = int(valid_idx.shape[0])

    has_duplicates = num_unique < num_valid
    if has_duplicates:
      map_nt = is_new_nt.cumsum(0) - 1
      map_tn = map_nt.view(n_traj, t_steps).transpose(0, 1).reshape(-1)
      valid_map: torch.Tensor | None = map_tn if all_valid else map_tn[valid_idx]
      depth_nt = depth.transpose(0, 1).reshape(total_steps, *self.depth_shape)
      depth_feat_u, depth_proj_u = self._encode_depth_branch(depth_nt[unique_idx_nt])
      depth_feat_valid = depth_feat_u[valid_map]
    else:
      valid_map = None
      depth_valid = depth_flat if all_valid else depth_flat[valid_idx]
      depth_feat_valid, depth_proj_u = self._encode_depth_branch(depth_valid)

    if all_valid:
      v_hat_seq = self.velocity_estimator.forward_sequence(
        proprio_valid.view(t_steps, n_traj, -1),
        depth_feat_valid.view(t_steps, n_traj, -1),
        (h_est_0, c_est_0),
      )  # [T, N_traj, 3]
      v_hat_valid = v_hat_seq.reshape(total_steps, 3)
      f_seq = self._fuse_with_preprojected(
        proprio_valid, v_hat_valid, depth_proj_u, gather_idx=valid_map
      ).view(t_steps, n_traj, -1)
    else:
      assert valid_idx is not None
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
      f_valid = self._fuse_with_preprojected(
        proprio_valid, v_hat_valid, depth_proj_u, gather_idx=valid_map
      )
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
      self.invalidate_rollout_cache()
      return
    if dones is None:
      self._h_gru = None
      self._h_est = None
      self._c_est = None
      self.invalidate_rollout_cache()
      return
    done_bool = dones.bool().reshape(-1)
    mask = ~done_bool.view(1, -1, 1)
    if self._h_gru is not None:
      self._h_gru = self._h_gru * mask.to(self._h_gru.device)
    if self._h_est is not None:
      self._h_est = self._h_est * mask.to(self._h_est.device)
    if self._c_est is not None:
      self._c_est = self._c_est * mask.to(self._c_est.device)
    if (
      self._rollout_cache_valid is not None
      and self._rollout_cache_valid.shape[0] == done_bool.shape[0]
    ):
      self._rollout_cache_valid = self._rollout_cache_valid & ~done_bool.to(
        self._rollout_cache_valid.device
      )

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

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenStateTuple = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    """Forward pass keeping the policy head and GaussianDistribution in FP32."""
    latent = self.get_latent(obs, masks=masks, hidden_state=hidden_state)
    with torch.amp.autocast(device_type=latent.device.type, enabled=False):
      latent_f32 = latent.float()
      if masks is not None and self.terrain_recon_head is not None:
        self.last_terrain_pred = self.terrain_recon_head(latent_f32)
      else:
        self.last_terrain_pred = None
      mlp_output = self.mlp(latent_f32)
      if self.distribution is not None:
        if stochastic_output:
          self.distribution.update(mlp_output)
          return self.distribution.sample()
        return self.distribution.deterministic_output(mlp_output)
      return mlp_output

  def as_onnx(self) -> nn.Module:
    return _OnnxCReFActor(self)
