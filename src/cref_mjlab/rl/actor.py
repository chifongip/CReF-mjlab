"""CReFActorModel compatible with rsl-rl-lib 5.5.2 (dual recurrent states + ONNX)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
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
DepthRefreshHint = tuple[Literal["all", "none", "partial"], torch.Tensor | None]


@dataclass
class PrepackedActorBatch:
  """Pre-deduplicated, bucket-padded recurrent micro-batch for CReFActorModel."""

  proprio_padded: torch.Tensor
  masks: torch.Tensor
  all_valid: bool
  valid_idx: torch.Tensor | None
  tn_unpad_idx: torch.Tensor | None
  unique_depth: torch.Tensor
  num_unique: int
  valid_map: torch.Tensor | None
  flat_pos: torch.Tensor | None
  g_max: int
  hidden_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
  batch_envs: int


def build_grouped_attention_index(
  valid_map: torch.Tensor,
  num_unique: int,
  min_g_max: int = 1,
) -> tuple[torch.Tensor, int]:
  """Build scatter/gather index ``flat_pos`` grouping queries by unique depth frame."""
  num_valid = int(valid_map.shape[0])
  if num_valid == 0 or num_unique == 0:
    return valid_map.new_empty((0,), dtype=torch.long), max(1, min_g_max)
  counts = torch.bincount(valid_map, minlength=num_unique)
  g_max = max(int(counts.max().item()), min_g_max)
  order = torch.argsort(valid_map, stable=True)
  sorted_u = valid_map[order]
  starts = torch.zeros(num_unique, dtype=torch.long, device=valid_map.device)
  if num_unique > 1:
    starts[1:] = counts[:-1].cumsum(0)
  slot = torch.arange(num_valid, dtype=torch.long, device=valid_map.device) - starts[sorted_u]
  flat_pos = torch.empty(num_valid, dtype=torch.long, device=valid_map.device)
  flat_pos[order] = sorted_u * g_max + slot
  return flat_pos, g_max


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

    # Persistent rollout recurrent hidden states: (h_gru, h_est, c_est), each [1, B, H].
    self._h_gru: torch.Tensor | None = None
    self._h_est: torch.Tensor | None = None
    self._c_est: torch.Tensor | None = None

    # Cached diagnostics for loss computation & analysis scripts.
    self.last_vel_pred: torch.Tensor | None = None
    self.last_highway_gate: torch.Tensor | None = None

    # Inference-only rollout cache for repeated 20 Hz depth frames at 50 Hz control.
    self._rollout_depth: torch.Tensor | None = None
    self._rollout_depth_is_copy: bool = False
    self._rollout_df: torch.Tensor | None = None
    self._rollout_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    self._rollout_ed: torch.Tensor | None = None
    self._rollout_cache_valid: torch.Tensor | None = None
    self._rollout_cache_dtype: torch.dtype | None = None

    # Optional torch.compile cache stored in a plain dict (never registers nn.Modules,
    # preserving clean state_dict keys and ONNX export).
    self._compile_mode: str | None = None
    self._cnn_chunk_size: int = 0
    self._compiled_fns: dict[str, Callable[..., Any]] = {}

  def enable_compiled_backbone(
    self, mode: str | None = "default", cnn_chunk_size: int = 512
  ) -> None:
    """Configure optional torch.compile acceleration and L2-cache CNN chunking."""
    self._cnn_chunk_size = max(0, int(cnn_chunk_size))
    if mode != self._compile_mode:
      self._compile_mode = mode
      self._compiled_fns.clear()

  def _get_compiled(
    self, key: str, fn: Callable[..., Any], dynamic: bool | None = None
  ) -> Callable[..., Any]:
    if self._compile_mode is None:
      return fn
    compiled = self._compiled_fns.get(key)
    if compiled is not None:
      return compiled
    try:
      compiled = torch.compile(fn, mode=self._compile_mode, dynamic=dynamic)
    except Exception:
      self._compile_mode = None
      self._compiled_fns.clear()
      return fn
    self._compiled_fns[key] = compiled
    return compiled

  def to(self, *args, **kwargs):
    res = super().to(*args, **kwargs)
    self.invalidate_rollout_cache()
    self._compiled_fns.clear()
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
    res = super().load_state_dict(state_dict, strict=strict, assign=assign)
    self.invalidate_rollout_cache()
    if assign:
      self._compiled_fns.clear()
      first_conv = self.depth_tokenizer.conv[0]
      if isinstance(first_conv, nn.Conv2d) and first_conv.weight.is_cuda:
        self.depth_tokenizer.to(memory_format=torch.channels_last)
        self.depth_compressor.to(memory_format=torch.channels_last)
    return res

  def invalidate_rollout_cache(self) -> None:
    """Clear inference-mode rollout depth feature cache (e.g. after weight updates)."""
    self._rollout_depth = None
    self._rollout_depth_is_copy = False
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

  def _encode_depth_branch_prepped(
    self, depth_in: torch.Tensor
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | torch.Tensor]:
    """Encode already-formatted depth tensor (for compiled CUDA training path)."""
    depth_feat = self.depth_compressor(depth_in)
    z_d = self.depth_tokenizer(depth_in)
    if self.cross_attn is not None:
      return depth_feat, self.cross_attn.project_kv(z_d)
    assert self.depth_ln_ablation is not None
    return depth_feat, self.depth_ln_ablation(z_d).mean(dim=1)

  def _fuse_grouped_block(
    self,
    proprio_norm: torch.Tensor,
    v_in: torch.Tensor,
    k_u: torch.Tensor,
    v_u: torch.Tensor,
    flat_pos: torch.Tensor,
    g_max: int,
  ) -> torch.Tensor:
    assert self.cross_attn is not None
    e_p = self.proprio_tokenizer(proprio_norm, v_in)
    x_t = self.cross_attn.attend_grouped(e_p, k_u, v_u, flat_pos, g_max)
    return self.fusion(x_t)

  def _fuse_with_preprojected(
    self,
    proprio_norm: torch.Tensor,
    v_hat: torch.Tensor,
    depth_proj: tuple[torch.Tensor, torch.Tensor] | torch.Tensor,
    gather_idx: torch.Tensor | None = None,
    flat_pos: torch.Tensor | None = None,
    g_max: int = 1,
  ) -> torch.Tensor:
    v_in = v_hat.detach() if self.detach_estimator else v_hat
    e_p = self.proprio_tokenizer(proprio_norm, v_in)  # [M, d]
    if self.cross_attn is not None:
      assert isinstance(depth_proj, tuple)
      k_u, v_u = depth_proj
      if flat_pos is not None:
        x_t = self.cross_attn.attend_grouped(e_p, k_u, v_u, flat_pos, g_max)
      elif gather_idx is not None:
        k, v = k_u[gather_idx], v_u[gather_idx]
        x_t = self.cross_attn.attend_preprojected(e_p, k, v)
      else:
        x_t = self.cross_attn.attend_preprojected(e_p, k_u, v_u)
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
    self,
    depth: torch.Tensor,
    refresh_hint: DepthRefreshHint | None = None,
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
    if refresh_hint is not None:
      mode, ids = refresh_hint
      if cache_mismatch or mode == "all":
        depth_feat, depth_proj = self._encode_depth_branch(depth)
        self._rollout_depth = depth
        self._rollout_depth_is_copy = False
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

      assert self._rollout_df is not None
      assert self._rollout_cache_valid is not None
      if mode == "partial" and ids is not None and ids.numel() > 0:
        depth_feat_new, depth_proj_new = self._encode_depth_branch(depth[ids])
        self._rollout_df[ids] = depth_feat_new
        if isinstance(depth_proj_new, tuple):
          assert self._rollout_kv is not None
          self._rollout_kv[0][ids] = depth_proj_new[0]
          self._rollout_kv[1][ids] = depth_proj_new[1]
        else:
          assert self._rollout_ed is not None
          self._rollout_ed[ids] = depth_proj_new
        self._rollout_cache_valid[ids] = True
        self._rollout_depth = depth
        self._rollout_depth_is_copy = False
      depth_proj_out: tuple[torch.Tensor, torch.Tensor] | torch.Tensor = (
        self._rollout_kv if self._rollout_kv is not None else self._rollout_ed  # type: ignore[assignment]
      )
      return self._rollout_df, depth_proj_out

    if cache_mismatch or not self._rollout_depth_is_copy:
      depth_feat, depth_proj = self._encode_depth_branch(depth)
      self._rollout_depth = depth.clone()
      self._rollout_depth_is_copy = True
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

    depth_proj_out = (
      self._rollout_kv if self._rollout_kv is not None else self._rollout_ed  # type: ignore[assignment]
    )
    return self._rollout_df, depth_proj_out

  def forward_rollout(
    self,
    obs: TensorDict,
    stochastic_output: bool = False,
    refresh_hint: DepthRefreshHint | None = None,
  ) -> torch.Tensor:
    """Inference-mode rollout forward using optional DepthObservationTerm refresh hints."""
    proprio = obs[self.proprio_obs_key]
    depth = obs[self.depth_obs_key]
    est_state = (
      (self._h_est, self._c_est)
      if self._h_est is not None and self._c_est is not None
      else None
    )
    if not torch.is_grad_enabled():
      proprio_norm = self.obs_normalizer(proprio)
      depth_feat, depth_proj = self._encode_depth_rollout_cached(depth, refresh_hint=refresh_hint)
      v_hat, (h_est_next, c_est_next) = self.velocity_estimator.forward_step(
        proprio_norm, depth_feat, est_state
      )
      f_t = self._fuse_with_preprojected(proprio_norm, v_hat, depth_proj)
      y_t, h_gru_next, beta = self.recurrent_fusion.forward_step(f_t, self._h_gru)
    else:
      y_t, (h_gru_next, h_est_next, c_est_next), v_hat, beta = self._forward_step_stateless(
        proprio=proprio, depth=depth, h_gru=self._h_gru, est_state=est_state
      )
    self._h_gru = h_gru_next
    self._h_est = h_est_next
    self._c_est = c_est_next
    self.last_vel_pred = v_hat
    self.last_highway_gate = beta
    with torch.amp.autocast(device_type=y_t.device.type, enabled=False):
      mlp_output = self.mlp(y_t.float())
      if self.distribution is not None:
        if stochastic_output:
          self.distribution.update(mlp_output)
          return self.distribution.sample()
        return self.distribution.deterministic_output(mlp_output)
      return mlp_output

  def _encode_depth_prepacked(
    self, depth_in: torch.Tensor, use_compile: bool
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | torch.Tensor]:
    """Encode unique depth frames in L2-cache-friendly chunks with optional compilation."""
    encode_fn = (
      self._get_compiled("encode_depth", self._encode_depth_branch_prepped)
      if use_compile
      else self._encode_depth_branch_prepped
    )
    chunk = self._cnn_chunk_size
    n_frames = depth_in.shape[0]
    if chunk <= 0 or n_frames <= chunk:
      return encode_fn(depth_in)

    dfs: list[torch.Tensor] = []
    if self.cross_attn is not None:
      ks: list[torch.Tensor] = []
      vs: list[torch.Tensor] = []
      for start in range(0, n_frames, chunk):
        df_c, proj_c = encode_fn(depth_in[start : start + chunk])
        assert isinstance(proj_c, tuple)
        dfs.append(df_c)
        ks.append(proj_c[0])
        vs.append(proj_c[1])
      return torch.cat(dfs, dim=0), (torch.cat(ks, dim=0), torch.cat(vs, dim=0))

    eds: list[torch.Tensor] = []
    for start in range(0, n_frames, chunk):
      df_c, ed_c = encode_fn(depth_in[start : start + chunk])
      assert isinstance(ed_c, torch.Tensor)
      dfs.append(df_c)
      eds.append(ed_c)
    return torch.cat(dfs, dim=0), torch.cat(eds, dim=0)

  def forward_prepacked(
    self,
    batch: PrepackedActorBatch,
    update_distribution: bool = True,
  ) -> torch.Tensor:
    """Fast PPO training forward over a pre-deduplicated, bucket-padded micro-batch."""
    if self._rollout_depth is not None:
      self.invalidate_rollout_cache()
    h_gru_0, h_est_0, c_est_0 = batch.hidden_state
    t_steps, n_traj = batch.proprio_padded.shape[0], batch.proprio_padded.shape[1]
    total_steps = t_steps * n_traj
    proprio_flat = batch.proprio_padded.reshape(total_steps, -1)

    if batch.all_valid:
      proprio_valid = self.obs_normalizer(proprio_flat)
    else:
      assert batch.valid_idx is not None
      proprio_valid = self.obs_normalizer(proprio_flat[batch.valid_idx])

    use_compile = self._compile_mode is not None and batch.unique_depth.is_cuda
    depth_feat_u, depth_proj_u = self._encode_depth_prepacked(batch.unique_depth, use_compile)

    if batch.valid_map is not None:
      depth_feat_valid = depth_feat_u[batch.valid_map]
    else:
      depth_feat_valid = depth_feat_u[: batch.num_unique]

    if batch.all_valid:
      v_hat_seq = self.velocity_estimator.forward_sequence(
        proprio_valid.view(t_steps, n_traj, -1),
        depth_feat_valid.view(t_steps, n_traj, -1),
        (h_est_0, c_est_0),
      )
      v_hat_valid = v_hat_seq.reshape(total_steps, 3)
    else:
      assert batch.valid_idx is not None
      proprio_seq_pad = proprio_valid.new_zeros((total_steps, proprio_valid.shape[-1]))
      proprio_seq_pad[batch.valid_idx] = proprio_valid
      depth_feat_pad = depth_feat_valid.new_zeros((total_steps, depth_feat_valid.shape[-1]))
      depth_feat_pad[batch.valid_idx] = depth_feat_valid
      v_hat_seq = self.velocity_estimator.forward_sequence(
        proprio_seq_pad.view(t_steps, n_traj, -1),
        depth_feat_pad.view(t_steps, n_traj, -1),
        (h_est_0, c_est_0),
      )
      v_hat_valid = v_hat_seq.reshape(total_steps, 3)[batch.valid_idx]

    v_in = v_hat_valid.detach() if self.detach_estimator else v_hat_valid
    if self.cross_attn is not None:
      assert isinstance(depth_proj_u, tuple)
      k_u, v_u = depth_proj_u
      if batch.flat_pos is not None:
        if use_compile:
          fuse_fn = self._get_compiled("fuse_grouped", self._fuse_grouped_block, dynamic=True)
          f_valid = fuse_fn(proprio_valid, v_in, k_u, v_u, batch.flat_pos, batch.g_max)
        else:
          f_valid = self._fuse_grouped_block(
            proprio_valid, v_in, k_u, v_u, batch.flat_pos, batch.g_max
          )
      else:
        e_p = self.proprio_tokenizer(proprio_valid, v_in)
        x_t = self.cross_attn.attend_preprojected(
          e_p, k_u[: batch.num_unique], v_u[: batch.num_unique]
        )
        f_valid = self.fusion(x_t)
    else:
      assert isinstance(depth_proj_u, torch.Tensor)
      e_d = (
        depth_proj_u[batch.valid_map]
        if batch.valid_map is not None
        else depth_proj_u[: batch.num_unique]
      )
      e_p = self.proprio_tokenizer(proprio_valid, v_in)
      f_valid = self.fusion(torch.cat([e_p, e_d], dim=-1))

    if batch.all_valid:
      y_seq, beta_seq = self.recurrent_fusion.forward_sequence(
        f_valid.view(t_steps, n_traj, -1), h_gru_0
      )
      latent = y_seq
      self.last_vel_pred = v_hat_seq
      self.last_highway_gate = beta_seq
    else:
      assert batch.valid_idx is not None and batch.tn_unpad_idx is not None
      f_pad = f_valid.new_zeros((total_steps, f_valid.shape[-1]))
      f_pad[batch.valid_idx] = f_valid
      y_seq, beta_seq = self.recurrent_fusion.forward_sequence(
        f_pad.view(t_steps, n_traj, -1), h_gru_0
      )
      latent = y_seq.reshape(total_steps, -1)[batch.tn_unpad_idx].view(
        t_steps, batch.batch_envs, -1
      )
      self.last_vel_pred = v_hat_seq.reshape(total_steps, 3)[batch.tn_unpad_idx].view(
        t_steps, batch.batch_envs, 3
      )
      self.last_highway_gate = beta_seq.reshape(total_steps, -1)[batch.tn_unpad_idx].view(
        t_steps, batch.batch_envs, -1
      )

    with torch.amp.autocast(device_type=latent.device.type, enabled=False):
      latent_fp32 = latent.float()
      if use_compile:
        mlp_fn = self._get_compiled("policy_mlp", lambda x: self.mlp(x))
        mlp_output = mlp_fn(latent_fp32)
      else:
        mlp_output = self.mlp(latent_fp32)
      if self.distribution is not None and update_distribution:
        self.distribution.update(mlp_output)
      return mlp_output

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
    flat_pos: torch.Tensor | None = None
    g_max = 1
    if has_duplicates:
      map_nt = is_new_nt.cumsum(0) - 1
      map_tn = map_nt.view(n_traj, t_steps).transpose(0, 1).reshape(-1)
      valid_map: torch.Tensor | None = map_tn if all_valid else map_tn[valid_idx]
      depth_nt = depth.transpose(0, 1).reshape(total_steps, *self.depth_shape)
      depth_feat_u, depth_proj_u = self._encode_depth_branch(depth_nt[unique_idx_nt])
      depth_feat_valid = depth_feat_u[valid_map]
      if self.cross_attn is not None:
        assert valid_map is not None
        flat_pos, g_max = build_grouped_attention_index(valid_map, num_unique)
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
        proprio_valid,
        v_hat_valid,
        depth_proj_u,
        gather_idx=valid_map,
        flat_pos=flat_pos,
        g_max=g_max,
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
        proprio_valid,
        v_hat_valid,
        depth_proj_u,
        gather_idx=valid_map,
        flat_pos=flat_pos,
        g_max=g_max,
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
      mlp_output = self.mlp(latent.float())
      if self.distribution is not None:
        if stochastic_output:
          self.distribution.update(mlp_output)
          return self.distribution.sample()
        return self.distribution.deterministic_output(mlp_output)
      return mlp_output

  def as_onnx(self) -> nn.Module:
    return _OnnxCReFActor(self)
