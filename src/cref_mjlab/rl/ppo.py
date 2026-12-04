"""Custom RSL-RL PPO adding joint auxiliary base-velocity estimator L2 supervision."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import chain
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

from cref_mjlab.rl.actor import (
  CReFActorModel,
  PrepackedActorBatch,
  build_grouped_attention_index,
)

_BUCKET_ALIGN_CUDA = 128


@dataclass
class _PrepackedMicroBatch:
  """One micro-batch slice within a PPO mini-batch."""

  env_start: int
  env_stop: int
  weight: float
  actor_batch: PrepackedActorBatch


@dataclass
class _PrepackedMiniBatch:
  """Pre-packed PPO mini-batch spanning [env_start:env_stop] across K micro-batches."""

  env_start: int
  env_stop: int
  micro_batches: list[_PrepackedMicroBatch]


def _choose_num_micro_batches(
  n_env_mb: int,
  t_steps: int,
  target_frames: int,
  is_cuda: bool,
) -> int:
  """Choose a deterministic micro-batch count dividing n_env_mb cleanly when possible."""
  if not is_cuda or target_frames <= 0 or n_env_mb <= 1:
    return 1
  # Nominal 20 Hz depth in 50 Hz control yields ~0.45 * T unique frames per env.
  nominal_unique_per_env = max(1, math.ceil(t_steps * 0.45))
  raw = max(1, math.ceil((n_env_mb * nominal_unique_per_env) / target_frames))
  if raw <= 1:
    return 1
  if raw >= n_env_mb:
    return n_env_mb
  # Snap up to the nearest exact divisor within 1.5x so all micro-batches share static shapes.
  max_probe = min(n_env_mb, int(math.ceil(raw * 1.5)))
  for candidate in range(raw, max_probe + 1):
    if n_env_mb % candidate == 0:
      return candidate
  return raw


def prepack_actor_micro_batch(
  proprio_slice: torch.Tensor,
  depth_slice: torch.Tensor,
  dones_slice: torch.Tensor,
  saved_h_slice: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
  depth_changed_slice: torch.Tensor | None,
  depth_dtype: torch.dtype,
  use_grouped_attn: bool,
  bucket_align: int = 1,
) -> PrepackedActorBatch:
  """Vectorized GPU trajectory splitting, depth deduplication, and bucket padding.

  Produces bit-identical trajectory ordering, masks, and hidden states to
  ``rsl_rl.utils.split_and_pad_trajectories`` without ever padding depth, critic,
  or privileged observations.
  """
  t_steps, b_envs = proprio_slice.shape[0], proprio_slice.shape[1]
  device = proprio_slice.device
  is_cuda = device.type == "cuda"
  depth_shape = depth_slice.shape[2:]

  last_was_done = torch.zeros((t_steps, b_envs), dtype=torch.bool, device=device)
  last_was_done[0] = True
  if t_steps > 1:
    last_was_done[1:] = dones_slice[:-1].bool()

  all_valid = not bool(last_was_done[1:].any()) if t_steps > 1 else True
  if all_valid:
    n_traj = b_envs
    proprio_padded = proprio_slice.contiguous()
    masks = torch.ones((t_steps, b_envs), dtype=torch.bool, device=device)
    valid_idx: torch.Tensor | None = None
    tn_unpad_idx: torch.Tensor | None = None
    flat_dst_tn: torch.Tensor | None = None
    h_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
      saved_h_slice[0][0].contiguous(),
      saved_h_slice[1][0].contiguous(),
      saved_h_slice[2][0].contiguous(),
    )
  else:
    start_bt = last_was_done.transpose(0, 1).reshape(-1)  # [B * T]
    traj_id = start_bt.cumsum(0) - 1
    n_traj = int(traj_id[-1].item()) + 1
    traj_start_k = torch.nonzero(start_bt, as_tuple=True)[0]
    t_pos = (
      torch.arange(b_envs * t_steps, dtype=torch.long, device=device)
      - traj_start_k[traj_id]
    )
    flat_dst_tn = t_pos * n_traj + traj_id

    proprio_dim = proprio_slice.shape[-1]
    proprio_padded = torch.zeros(
      (t_steps * n_traj, proprio_dim), dtype=proprio_slice.dtype, device=device
    )
    proprio_padded[flat_dst_tn] = proprio_slice.transpose(0, 1).reshape(
      b_envs * t_steps, proprio_dim
    )
    proprio_padded = proprio_padded.view(t_steps, n_traj, proprio_dim)

    masks_flat = torch.zeros((t_steps * n_traj,), dtype=torch.bool, device=device)
    masks_flat[flat_dst_tn] = True
    masks = masks_flat.view(t_steps, n_traj)
    valid_idx = torch.nonzero(masks_flat, as_tuple=True)[0]
    tn_unpad_idx = flat_dst_tn.view(b_envs, t_steps).transpose(0, 1).reshape(-1)
    h_batch = (
      saved_h_slice[0]
      .permute(2, 0, 1, 3)
      .reshape(b_envs * t_steps, saved_h_slice[0].shape[1], saved_h_slice[0].shape[3])[
        traj_start_k
      ]
      .transpose(0, 1)
      .contiguous(),
      saved_h_slice[1]
      .permute(2, 0, 1, 3)
      .reshape(b_envs * t_steps, saved_h_slice[1].shape[1], saved_h_slice[1].shape[3])[
        traj_start_k
      ]
      .transpose(0, 1)
      .contiguous(),
      saved_h_slice[2]
      .permute(2, 0, 1, 3)
      .reshape(b_envs * t_steps, saved_h_slice[2].shape[1], saved_h_slice[2].shape[3])[
        traj_start_k
      ]
      .transpose(0, 1)
      .contiguous(),
    )

  # Exact temporal depth deduplication without padding depth.
  is_new_tb = last_was_done.clone()
  if t_steps > 1:
    if depth_changed_slice is not None:
      is_new_tb[1:] = is_new_tb[1:] | depth_changed_slice[1:]
    else:
      changed = (depth_slice[1:] != depth_slice[:-1]).amax(dim=(-3, -2, -1))
      is_new_tb[1:] = is_new_tb[1:] | changed

  is_new_bt = is_new_tb.transpose(0, 1).reshape(-1)
  unique_idx_bt = torch.nonzero(is_new_bt, as_tuple=True)[0]
  num_unique = int(unique_idx_bt.shape[0])
  num_valid = b_envs * t_steps

  uid_bt = is_new_bt.cumsum(0) - 1
  if all_valid:
    valid_map_raw = uid_bt.view(b_envs, t_steps).transpose(0, 1).reshape(-1)
  else:
    assert flat_dst_tn is not None and valid_idx is not None
    uid_tn = torch.empty((t_steps * n_traj,), dtype=torch.long, device=device)
    uid_tn[flat_dst_tn] = uid_bt
    valid_map_raw = uid_tn[valid_idx]

  depth_bt = depth_slice.transpose(0, 1).reshape(num_valid, *depth_shape)
  u_raw = depth_bt[unique_idx_bt]

  has_duplicates = num_unique < num_valid
  if has_duplicates:
    valid_map: torch.Tensor | None = valid_map_raw
    if use_grouped_attn:
      flat_pos: torch.Tensor | None
      flat_pos, g_max = build_grouped_attention_index(
        valid_map_raw, num_unique, min_g_max=3 if is_cuda else 1
      )
    else:
      flat_pos = None
      g_max = 1
  else:
    u_raw = u_raw[valid_map_raw]
    valid_map = None
    flat_pos = None
    g_max = 1

  if bucket_align > 1:
    eff_align = 512 if (bucket_align == _BUCKET_ALIGN_CUDA and num_unique >= 512) else bucket_align
    u_padded = max(eff_align, ((num_unique + eff_align - 1) // eff_align) * eff_align)
  else:
    u_padded = num_unique

  if u_padded == num_unique:
    unique_depth = u_raw.to(dtype=depth_dtype)
    if is_cuda:
      unique_depth = unique_depth.contiguous(memory_format=torch.channels_last)
  else:
    unique_depth = torch.zeros((u_padded, *depth_shape), dtype=depth_dtype, device=device)
    if is_cuda:
      unique_depth = unique_depth.contiguous(memory_format=torch.channels_last)
    unique_depth[:num_unique].copy_(u_raw.to(dtype=depth_dtype))

  return PrepackedActorBatch(
    proprio_padded=proprio_padded,
    masks=masks,
    all_valid=all_valid,
    valid_idx=valid_idx,
    tn_unpad_idx=tn_unpad_idx,
    unique_depth=unique_depth,
    num_unique=num_unique,
    valid_map=valid_map,
    flat_pos=flat_pos,
    g_max=g_max,
    hidden_state=h_batch,
    batch_envs=b_envs,
  )


class CReFPPO(PPO):
  """PPO extended with L2 velocity estimator supervision (Section II.B.1, Eq. 7)."""

  def __init__(
    self,
    *args,
    vel_estimator_loss_coef: float = 1.0,
    vel_obs_key: str = "priv_base_lin_vel",
    min_learning_rate: float = 5e-5,
    mixed_precision_dtype: Literal["float16", "bfloat16"] = "float16",
    micro_batch_target_frames: int = 12288,
    depth_cnn_chunk_size: int = 512,
    backbone_compile_mode: str | None = "default",
    check_rollout_finite: bool = True,
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.vel_estimator_loss_coef = float(vel_estimator_loss_coef)
    self.vel_obs_key = vel_obs_key
    self.min_learning_rate = float(min_learning_rate)
    self.mixed_precision_dtype: Literal["float16", "bfloat16"] = mixed_precision_dtype
    self.micro_batch_target_frames = int(micro_batch_target_frames)
    self.depth_cnn_chunk_size = int(depth_cnn_chunk_size)
    self.backbone_compile_mode = backbone_compile_mode
    self.check_rollout_finite = bool(check_rollout_finite)
    self._device_type = torch.device(self.device).type

    if mixed_precision_dtype == "float16":
      self._amp_dtype = torch.float16
    elif mixed_precision_dtype == "bfloat16":
      self._amp_dtype = torch.bfloat16
    else:
      raise ValueError(f"Unsupported mixed_precision_dtype: {mixed_precision_dtype!r}")

    self._use_amp = bool(self.use_mixed_precision and self._device_type == "cuda")
    self._use_grad_scaler = bool(self._use_amp and self._amp_dtype == torch.float16)
    self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self._use_grad_scaler)

    # Keep cuDNN benchmarking disabled during rollout where arbitrary partial-reset batch
    # sizes occur; enable selectively during update() on bucket-padded multiples of 128.
    if self._device_type == "cuda":
      torch.backends.cudnn.benchmark = False
      if isinstance(self.actor, CReFActorModel):
        self.actor.enable_compiled_backbone(
          self.backbone_compile_mode, cnn_chunk_size=self.depth_cnn_chunk_size
        )

    self._compiled_critic_fn: Callable[[torch.Tensor], torch.Tensor] | None = None

    # Optional DepthObservationTerm reference for zero-pixel-diff rollout & dedup tracking.
    self._depth_obs_term: Any | None = None
    self._rollout_depth_changed: torch.Tensor | None = None
    self._rollout_depth_changed_valid: list[bool] = []

    # Upgrade standard Adam/AdamW to fused CUDA kernel (exact math, 1 kernel launch/step).
    if self._device_type == "cuda" and type(self.optimizer) in (
      torch.optim.Adam,
      torch.optim.AdamW,
    ):
      params = list(dict.fromkeys(chain(self.actor.parameters(), self.critic.parameters())))
      opt_cls = type(self.optimizer)
      self.optimizer = opt_cls(params, lr=self.learning_rate, fused=True)

  def attach_depth_obs_term(self, term: Any | None) -> None:
    """Attach DepthObservationTerm for exact 20 Hz refresh hints during rollouts."""
    self._depth_obs_term = term
    self._rollout_depth_changed = None
    self._rollout_depth_changed_valid = []

  def _forward_critic_flat(self, critic_x: torch.Tensor) -> torch.Tensor:
    """Evaluate non-recurrent MLP critic directly on [T, B, D_c] without depth unpadding."""
    if self._device_type == "cuda" and self.backbone_compile_mode is not None:
      if self._compiled_critic_fn is None:
        try:
          self._compiled_critic_fn = torch.compile(
            lambda x: self.critic.mlp(self.critic.obs_normalizer(x)),
            mode=self.backbone_compile_mode,
          )
        except Exception:
          self._compiled_critic_fn = lambda x: self.critic.mlp(self.critic.obs_normalizer(x))
      return self._compiled_critic_fn(critic_x)
    return self.critic.mlp(self.critic.obs_normalizer(critic_x))

  def _check_rollout_storage_finite(self) -> None:
    """Single-sync batched NaN/Inf check across the entire collected rollout."""
    all_finite = torch.isfinite(self.storage.rewards).all()
    for tensor in self.storage.observations.values():
      all_finite = all_finite & torch.isfinite(tensor).all()
    if bool(all_finite.item()):
      return
    for key, tensor in self.storage.observations.items():
      if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(
          f"Observation group '{key}' collected during rollout contains NaN or Inf values."
        )
    raise ValueError("Rewards collected during rollout contain NaN or Inf values.")

  def _record_rollout_refresh_hint(
    self, obs: TensorDict
  ) -> tuple[Literal["all", "none", "partial"], torch.Tensor | None] | None:
    term = self._depth_obs_term
    if term is None or not isinstance(self.actor, CReFActorModel):
      return None
    depth_tensor = obs[self.actor.depth_obs_key]
    step_idx = self.storage.step
    t_max = self.storage.num_transitions_per_env
    if (
      self._rollout_depth_changed is None
      or self._rollout_depth_changed.shape != (t_max, self.storage.num_envs)
      or self._rollout_depth_changed.device != depth_tensor.device
    ):
      self._rollout_depth_changed = torch.ones(
        (t_max, self.storage.num_envs), dtype=torch.bool, device=depth_tensor.device
      )
      self._rollout_depth_changed_valid = [False] * t_max

    if not term.matches_tensor(depth_tensor):
      if 0 <= step_idx < t_max:
        self._rollout_depth_changed_valid[step_idx] = False
      return None

    mode, ids = term.get_refresh_hint()
    if 0 <= step_idx < t_max:
      if mode == "all":
        self._rollout_depth_changed[step_idx].fill_(True)
      elif mode == "none":
        self._rollout_depth_changed[step_idx].fill_(False)
      else:
        self._rollout_depth_changed[step_idx].fill_(False)
        if ids is not None and ids.numel() > 0:
          self._rollout_depth_changed[step_idx, ids] = True
      self._rollout_depth_changed_valid[step_idx] = True
    return mode, ids

  def act(self, obs: TensorDict) -> torch.Tensor:
    """Sample actions under optional AMP backbone autocast while storing FP32 transitions."""
    self.transition.hidden_states = (
      self.actor.get_hidden_state(),
      self.critic.get_hidden_state(),
    )
    refresh_hint = self._record_rollout_refresh_hint(obs)
    with torch.amp.autocast(
      device_type=self._device_type,
      enabled=self._use_amp,
      dtype=self._amp_dtype,
    ):
      if isinstance(self.actor, CReFActorModel):
        actions = self.actor.forward_rollout(
          obs, stochastic_output=True, refresh_hint=refresh_hint
        )
      else:
        actions = self.actor(obs, stochastic_output=True)
    self.transition.actions = actions.detach().float()
    self.transition.values = self.critic(obs).detach().float()
    self.transition.actions_log_prob = (
      self.actor.get_output_log_prob(self.transition.actions).detach().float()
    )
    self.transition.distribution_params = tuple(
      p.detach().float() for p in self.actor.output_distribution_params
    )
    self.transition.observations = obs
    return self.transition.actions

  def _prepack_rollout_minibatches(self) -> list[_PrepackedMiniBatch]:
    assert isinstance(self.actor, CReFActorModel)
    assert self.storage.saved_hidden_state_a is not None
    proprio_all = self.storage.observations[self.actor.proprio_obs_key]
    depth_all = self.storage.observations[self.actor.depth_obs_key]
    dones_all = self.storage.dones.squeeze(-1)
    saved_h_all = self.storage.saved_hidden_state_a
    assert isinstance(saved_h_all, list) and len(saved_h_all) == 3

    t_steps = self.storage.num_transitions_per_env
    num_envs = self.storage.num_envs
    is_cuda = self._device_type == "cuda"
    depth_dtype = self._amp_dtype if self._use_amp else torch.float32
    bucket_align = _BUCKET_ALIGN_CUDA if is_cuda else 1
    use_grouped = self.actor.cross_attn is not None

    depth_changed_all: torch.Tensor | None = None
    if (
      self._rollout_depth_changed is not None
      and len(self._rollout_depth_changed_valid) == t_steps
      and (t_steps <= 1 or all(self._rollout_depth_changed_valid[1:]))
    ):
      depth_changed_all = self._rollout_depth_changed

    minibatches: list[_PrepackedMiniBatch] = []
    with torch.no_grad():
      for i in range(self.num_mini_batches):
        mb_start = i * num_envs // self.num_mini_batches
        mb_stop = (i + 1) * num_envs // self.num_mini_batches
        n_env_mb = mb_stop - mb_start
        num_micro = _choose_num_micro_batches(
          n_env_mb=n_env_mb,
          t_steps=t_steps,
          target_frames=self.micro_batch_target_frames,
          is_cuda=is_cuda,
        )
        micro_batches: list[_PrepackedMicroBatch] = []
        for k in range(num_micro):
          s_k = mb_start + (k * n_env_mb) // num_micro
          e_k = mb_start + ((k + 1) * n_env_mb) // num_micro
          if e_k <= s_k:
            continue
          h_slice = (
            saved_h_all[0][:, :, s_k:e_k, :],
            saved_h_all[1][:, :, s_k:e_k, :],
            saved_h_all[2][:, :, s_k:e_k, :],
          )
          dc_slice = depth_changed_all[:, s_k:e_k] if depth_changed_all is not None else None
          actor_batch = prepack_actor_micro_batch(
            proprio_slice=proprio_all[:, s_k:e_k],
            depth_slice=depth_all[:, s_k:e_k],
            dones_slice=dones_all[:, s_k:e_k],
            saved_h_slice=h_slice,
            depth_changed_slice=dc_slice,
            depth_dtype=depth_dtype,
            use_grouped_attn=use_grouped,
            bucket_align=bucket_align,
          )
          micro_batches.append(
            _PrepackedMicroBatch(
              env_start=s_k,
              env_stop=e_k,
              weight=(e_k - s_k) / float(n_env_mb),
              actor_batch=actor_batch,
            )
          )
        minibatches.append(
          _PrepackedMiniBatch(
            env_start=mb_start,
            env_stop=mb_stop,
            micro_batches=micro_batches,
          )
        )
    return minibatches

  def _apply_adaptive_lr(self, kl_mean: torch.Tensor) -> None:
    if self.is_multi_gpu:
      torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
      kl_mean = kl_mean / self.gpu_world_size
    if self.gpu_global_rank == 0:
      kl_val = float(kl_mean.item())
      if kl_val > self.desired_kl * 2.0:
        self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
      elif kl_val < self.desired_kl / 2.0 and kl_val > 0.0:
        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
    if self.is_multi_gpu:
      lr_tensor = torch.tensor(self.learning_rate, device=self.device)
      torch.distributed.broadcast(lr_tensor, src=0)
      self.learning_rate = float(lr_tensor.item())
    for param_group in self.optimizer.param_groups:
      param_group["lr"] = self.learning_rate

  def _update_prepacked(self) -> dict[str, float]:
    assert isinstance(self.actor, CReFActorModel)
    assert self.storage.distribution_params is not None

    mean_value_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_surrogate_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_entropy = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_vel_loss = torch.zeros((), device=self.device, dtype=torch.float32)

    minibatches = self._prepack_rollout_minibatches()
    critic_groups = list(self.critic.obs_groups)
    single_critic_group = critic_groups[0] if len(critic_groups) == 1 else None
    vel_target_all = self.storage.observations[self.vel_obs_key]
    actions_all = self.storage.actions
    values_old_all = self.storage.values
    returns_all = self.storage.returns
    advantages_all = self.storage.advantages
    old_logp_all = self.storage.actions_log_prob
    old_dist_all = self.storage.distribution_params
    adaptive_kl = self.desired_kl is not None and self.schedule == "adaptive"

    for _epoch in range(self.num_learning_epochs):
      for mb in minibatches:
        mb_adv = advantages_all[:, mb.env_start : mb.env_stop]
        if self.normalize_advantage_per_mini_batch and mb_adv.numel() > 1:
          with torch.no_grad():
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

        self.optimizer.zero_grad(set_to_none=True)
        kl_accum = torch.zeros((), device=self.device, dtype=torch.float32)

        for micro in mb.micro_batches:
          s_k, e_k, w_k = micro.env_start, micro.env_stop, micro.weight
          with torch.amp.autocast(
            device_type=self._device_type,
            enabled=self._use_amp,
            dtype=self._amp_dtype,
          ):
            self.actor.forward_prepacked(micro.actor_batch, update_distribution=True)

          actions_k = actions_all[:, s_k:e_k]
          actions_log_prob = self.actor.get_output_log_prob(actions_k)

          if single_critic_group is not None:
            critic_x = self.storage.observations[single_critic_group][:, s_k:e_k]
          else:
            critic_x = torch.cat(
              [self.storage.observations[g][:, s_k:e_k] for g in critic_groups], dim=-1
            )
          values = self._forward_critic_flat(critic_x)

          distribution_params = self.actor.output_distribution_params
          entropy = self.actor.output_entropy

          if adaptive_kl:
            with torch.inference_mode():
              old_params_k = tuple(p[:, s_k:e_k] for p in old_dist_all)
              kl = self.actor.get_kl_divergence(old_params_k, distribution_params)
              kl_accum = kl_accum + w_k * torch.mean(kl)

          adv_k = mb_adv[:, s_k - mb.env_start : e_k - mb.env_start].squeeze(-1)
          old_logp_k = old_logp_all[:, s_k:e_k].squeeze(-1)
          ratio = torch.exp(actions_log_prob - old_logp_k)
          surrogate = -adv_k * ratio
          surrogate_clipped = -adv_k * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
          )
          surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

          val_old_k = values_old_all[:, s_k:e_k]
          ret_k = returns_all[:, s_k:e_k]
          if self.use_clipped_value_loss:
            value_clipped = val_old_k + (values - val_old_k).clamp(
              -self.clip_param, self.clip_param
            )
            value_losses = (values - ret_k).pow(2)
            value_losses_clipped = (value_clipped - ret_k).pow(2)
            value_loss = torch.max(value_losses, value_losses_clipped).mean()
          else:
            value_loss = (ret_k - values).pow(2).mean()

          vel_pred = self.actor.last_vel_pred
          assert vel_pred is not None
          vel_loss = F.mse_loss(vel_pred.float(), vel_target_all[:, s_k:e_k].float())

          entropy_mean = entropy.mean()
          loss = (
            surrogate_loss
            + self.value_loss_coef * value_loss
            - self.entropy_coef * entropy_mean
            + self.vel_estimator_loss_coef * vel_loss
          )
          scaled_loss = loss if w_k == 1.0 else (loss * w_k)
          self.grad_scaler.scale(scaled_loss).backward()

          mean_value_loss += value_loss.detach() * w_k
          mean_surrogate_loss += surrogate_loss.detach() * w_k
          mean_entropy += entropy_mean.detach() * w_k
          mean_vel_loss += vel_loss.detach() * w_k

        if adaptive_kl:
          self._apply_adaptive_lr(kl_accum)

        if self.is_multi_gpu:
          self.reduce_parameters()
        self.grad_scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    return {
      "value": (mean_value_loss / num_updates).item(),
      "surrogate": (mean_surrogate_loss / num_updates).item(),
      "entropy": (mean_entropy / num_updates).item(),
      "velocity_estimator": (mean_vel_loss / num_updates).item(),
    }

  def _update_fallback(self) -> dict[str, float]:
    mean_value_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_surrogate_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_entropy = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_vel_loss = torch.zeros((), device=self.device, dtype=torch.float32)

    generator = self.storage.recurrent_mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    )

    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]
      if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (
            batch.advantages.std() + 1e-8
          )

      with torch.amp.autocast(
        device_type=self._device_type,
        enabled=self._use_amp,
        dtype=self._amp_dtype,
      ):
        self.actor(
          batch.observations,
          masks=batch.masks,
          hidden_state=batch.hidden_states[0],
          stochastic_output=True,
        )

      actions_log_prob = self.actor.get_output_log_prob(batch.actions)
      values = self.critic(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[1],
      )
      distribution_params = tuple(
        p[:original_batch_size] for p in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, distribution_params
          )
          self._apply_adaptive_lr(torch.mean(kl))

      ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))
      surrogate = -batch.advantages.squeeze(-1) * ratio
      surrogate_clipped = -batch.advantages.squeeze(-1) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (batch.returns - values).pow(2).mean()

      vel_target = unpad_trajectories(
        batch.observations[self.vel_obs_key], batch.masks
      )
      vel_pred = self.actor.last_vel_pred
      assert vel_pred is not None
      vel_loss = F.mse_loss(vel_pred.float(), vel_target.float())

      entropy_mean = entropy.mean()
      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy_mean
        + self.vel_estimator_loss_coef * vel_loss
      )

      self.optimizer.zero_grad(set_to_none=True)
      self.grad_scaler.scale(loss).backward()
      if self.is_multi_gpu:
        self.reduce_parameters()
      self.grad_scaler.unscale_(self.optimizer)
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.grad_scaler.step(self.optimizer)
      self.grad_scaler.update()

      mean_value_loss += value_loss.detach()
      mean_surrogate_loss += surrogate_loss.detach()
      mean_entropy += entropy_mean.detach()
      mean_vel_loss += vel_loss.detach()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    return {
      "value": (mean_value_loss / num_updates).item(),
      "surrogate": (mean_surrogate_loss / num_updates).item(),
      "entropy": (mean_entropy / num_updates).item(),
      "velocity_estimator": (mean_vel_loss / num_updates).item(),
    }

  def update(self) -> dict[str, float]:
    if hasattr(self.actor, "invalidate_rollout_cache"):
      self.actor.invalidate_rollout_cache()
    if self.check_rollout_finite:
      self._check_rollout_storage_finite()

    use_prepacked = (
      isinstance(self.actor, CReFActorModel)
      and not self.critic.is_recurrent
      and self.critic.distribution is None
      and self.storage.saved_hidden_state_a is not None
    )

    prev_cudnn_bench = torch.backends.cudnn.benchmark if self._device_type == "cuda" else False
    try:
      if self._device_type == "cuda" and use_prepacked:
        torch.backends.cudnn.benchmark = True
      if use_prepacked:
        loss_dict = self._update_prepacked()
      else:
        loss_dict = self._update_fallback()
    finally:
      if self._device_type == "cuda":
        torch.backends.cudnn.benchmark = prev_cudnn_bench

    if hasattr(self.actor, "invalidate_rollout_cache"):
      self.actor.invalidate_rollout_cache()

    obs = self.storage.observations.flatten(0, 1)
    self.actor.update_normalization(obs)
    self.critic.update_normalization(obs)

    self.storage.clear()
    if self._rollout_depth_changed_valid:
      self._rollout_depth_changed_valid = [False] * len(self._rollout_depth_changed_valid)

    return loss_dict

  def save(self) -> dict:
    saved_dict = super().save()
    if self._use_grad_scaler:
      saved_dict["grad_scaler_state_dict"] = self.grad_scaler.state_dict()
    return saved_dict

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    load_iter = super().load(loaded_dict, load_cfg, strict)
    if (
      (load_cfg is None or load_cfg.get("optimizer"))
      and "grad_scaler_state_dict" in loaded_dict
      and self._use_grad_scaler
    ):
      self.grad_scaler.load_state_dict(loaded_dict["grad_scaler_state_dict"])
    return load_iter
