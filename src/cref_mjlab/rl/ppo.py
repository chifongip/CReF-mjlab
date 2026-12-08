"""Custom RSL-RL PPO adding joint auxiliary base-velocity estimator L2 supervision."""

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict


def _flatten_tensor_for_comm(tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
  """Return a contiguous 1D view/copy for distributed collectives and whether copy-back is needed.

  Handles ``torch.channels_last`` 4D Conv2d weights/gradients with a zero-copy NHWC view so
  in-place reductions and broadcasts preserve the ``channels_last`` memory format.
  """
  if tensor.is_contiguous():
    return tensor.view(-1), False
  if tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
    return tensor.permute(0, 2, 3, 1).view(-1), False
  return tensor.contiguous().view(-1), True


class CReFPPO(PPO):
  """PPO extended with L2 velocity estimator supervision (Section II.B.1, Eq. 7)."""

  def __init__(
    self,
    *args,
    vel_estimator_loss_coef: float = 1.0,
    vel_obs_key: str = "priv_base_lin_vel",
    terrain_recon_loss_coef: float = 0.5,
    terrain_obs_key: str = "priv_terrain_scan",
    terrain_recon_clip: tuple[float, float] = (-1.5, 2.5),
    min_learning_rate: float = 5e-5,
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.vel_estimator_loss_coef = float(vel_estimator_loss_coef)
    self.vel_obs_key = vel_obs_key
    self.terrain_recon_loss_coef = float(terrain_recon_loss_coef)
    self.terrain_obs_key = terrain_obs_key
    self.terrain_recon_clip = (float(terrain_recon_clip[0]), float(terrain_recon_clip[1]))
    self.min_learning_rate = float(min_learning_rate)
    self._device_type = torch.device(self.device).type

    # Dynamic deduplicated/masked Conv2d batch sizes vary slightly every mini-batch due to
    # stochastic episode resets; disable cuDNN exhaustive re-benchmarking per unique batch size.
    if self._device_type == "cuda":
      torch.backends.cudnn.benchmark = False

    # Upgrade standard Adam/AdamW to fused CUDA kernel (exact math, 1 kernel launch/step).
    if self._device_type == "cuda" and type(self.optimizer) in (
      torch.optim.Adam,
      torch.optim.AdamW,
    ):
      params = list(dict.fromkeys(chain(self.actor.parameters(), self.critic.parameters())))
      opt_cls = type(self.optimizer)
      self.optimizer = opt_cls(params, lr=self.learning_rate, fused=True)

  def act(self, obs: TensorDict) -> torch.Tensor:
    """Sample actions under optional BF16 backbone autocast while storing FP32 transitions."""
    self.transition.hidden_states = (
      self.actor.get_hidden_state(),
      self.critic.get_hidden_state(),
    )
    with torch.amp.autocast(
      device_type=self._device_type,
      enabled=self.use_mixed_precision,
      dtype=torch.bfloat16,
    ):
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

  def update(self) -> dict[str, float]:
    if hasattr(self.actor, "invalidate_rollout_cache"):
      self.actor.invalidate_rollout_cache()

    mean_value_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_surrogate_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_entropy = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_vel_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    mean_terrain_loss = torch.zeros((), device=self.device, dtype=torch.float32)
    has_terrain_loss = False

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

      # Run heavy actor visual/multimodal/recurrent backbone in BF16 when enabled;
      # actor.forward() exits autocast for policy_mlp + GaussianDistribution, and
      # critic / KL / ratio / PPO & velocity losses stay strictly in FP32.
      with torch.amp.autocast(
        device_type=self._device_type,
        enabled=self.use_mixed_precision,
        dtype=torch.bfloat16,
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
          kl_mean = torch.mean(kl)
          if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size
          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(self.min_learning_rate, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
              self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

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

      # Auxiliary L2 velocity estimator loss over valid (unpadded) trajectory steps.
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

      # Optional auxiliary underfoot terrain height-scan reconstruction loss (PIE/START style).
      terrain_pred = getattr(self.actor, "last_terrain_pred", None)
      if (
        self.terrain_recon_loss_coef > 0.0
        and terrain_pred is not None
        and self.terrain_obs_key in batch.observations
      ):
        terrain_target = (
          unpad_trajectories(batch.observations[self.terrain_obs_key], batch.masks)
          .float()
          .clamp(self.terrain_recon_clip[0], self.terrain_recon_clip[1])
        )
        terrain_loss = F.mse_loss(terrain_pred.float(), terrain_target)
        loss = loss + self.terrain_recon_loss_coef * terrain_loss
        mean_terrain_loss += terrain_loss.detach()
        has_terrain_loss = True

      self.optimizer.zero_grad(set_to_none=True)
      loss.backward()
      if self.is_multi_gpu:
        self.reduce_parameters()
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()

      mean_value_loss += value_loss.detach()
      mean_surrogate_loss += surrogate_loss.detach()
      mean_entropy += entropy_mean.detach()
      mean_vel_loss += vel_loss.detach()

    if hasattr(self.actor, "invalidate_rollout_cache"):
      self.actor.invalidate_rollout_cache()

    obs = self.storage.observations.flatten(0, 1)
    self.actor.update_normalization(obs)
    self.critic.update_normalization(obs)

    num_updates = self.num_learning_epochs * self.num_mini_batches
    self.storage.clear()

    metrics = {
      "value": (mean_value_loss / num_updates).item(),
      "surrogate": (mean_surrogate_loss / num_updates).item(),
      "entropy": (mean_entropy / num_updates).item(),
      "velocity_estimator": (mean_vel_loss / num_updates).item(),
    }
    if has_terrain_loss:
      metrics["terrain_recon"] = (mean_terrain_loss / num_updates).item()
    return metrics

  def broadcast_parameters(self) -> None:
    """Broadcast model parameters and buffers across ranks (channels_last-safe)."""
    models = [self._raw_actor, self._raw_critic]
    if self.rnd:
      models += [self.rnd.predictor, self.rnd.target]
    for model in models:
      for tensor in model.state_dict().values():
        flat, needs_copy_back = _flatten_tensor_for_comm(tensor)
        torch.distributed.broadcast(flat, src=0)
        if needs_copy_back:
          tensor.copy_(flat.view_as(tensor))
    if hasattr(self.actor, "invalidate_rollout_cache"):
      self.actor.invalidate_rollout_cache()

  def reduce_parameters(self) -> None:
    """Average parameter gradients across ranks in bounded buckets (channels_last-safe)."""
    raw_params = chain(self.actor.parameters(), self.critic.parameters())
    if self.rnd:
      raw_params = chain(raw_params, self.rnd.parameters())
    params = list(dict.fromkeys(raw_params))

    bucket_bytes = max(1, int(self.grad_reduce_bucket_mb * 1024 * 1024))
    grad_entries: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
    for param in params:
      if param.grad is not None:
        flat, needs_copy_back = _flatten_tensor_for_comm(param.grad)
        grad_entries.append((param.grad, flat, needs_copy_back))

    start = 0
    while start < len(grad_entries):
      orig_grad, flat_grad, needs_copy_back = grad_entries[start]
      nbytes = flat_grad.numel() * flat_grad.element_size()
      if nbytes > bucket_bytes:
        chunk_numel = max(1, bucket_bytes // flat_grad.element_size())
        for offset in range(0, flat_grad.numel(), chunk_numel):
          chunk = flat_grad.narrow(0, offset, min(chunk_numel, flat_grad.numel() - offset))
          torch.distributed.all_reduce(chunk, op=torch.distributed.ReduceOp.SUM)
          chunk /= self.gpu_world_size
        if needs_copy_back:
          orig_grad.copy_(flat_grad.view_as(orig_grad))
        start += 1
        continue

      filled_bytes = 0
      end = start
      first_dtype = flat_grad.dtype
      while end < len(grad_entries):
        _, g_flat, _ = grad_entries[end]
        if g_flat.dtype != first_dtype:
          break
        grad_bytes = g_flat.numel() * g_flat.element_size()
        if filled_bytes + grad_bytes > bucket_bytes:
          break
        filled_bytes += grad_bytes
        end += 1

      packed = torch.cat([g_flat for _, g_flat, _ in grad_entries[start:end]])
      torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
      packed /= self.gpu_world_size
      offset = 0
      for orig_g, g_flat, copy_back in grad_entries[start:end]:
        numel = g_flat.numel()
        g_flat.copy_(packed[offset : offset + numel])
        if copy_back:
          orig_g.copy_(g_flat.view_as(orig_g))
        offset += numel
      start = end
