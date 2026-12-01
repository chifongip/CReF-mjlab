"""Custom RSL-RL PPO adding joint auxiliary base-velocity estimator L2 supervision."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.utils import unpad_trajectories


class CReFPPO(PPO):
  """PPO extended with L2 velocity estimator supervision (Section II.B.1, Eq. 7)."""

  def __init__(
    self,
    *args,
    vel_estimator_loss_coef: float = 1.0,
    vel_obs_key: str = "priv_base_lin_vel",
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.vel_estimator_loss_coef = float(vel_estimator_loss_coef)
    self.vel_obs_key = vel_obs_key

  def update(self) -> dict[str, float]:
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_vel_loss = 0.0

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
        device_type=torch.device(self.device).type,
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
                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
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
        vel_loss = F.mse_loss(vel_pred, vel_target)

        loss = (
          surrogate_loss
          + self.value_loss_coef * value_loss
          - self.entropy_coef * entropy.mean()
          + self.vel_estimator_loss_coef * vel_loss
        )

      self.optimizer.zero_grad()
      loss.backward()
      if self.is_multi_gpu:
        self.reduce_parameters()
      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      mean_vel_loss += vel_loss.item()

    obs = self.storage.observations.flatten(0, 1)
    self.actor.update_normalization(obs)
    self.critic.update_normalization(obs)

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    mean_vel_loss /= num_updates

    self.storage.clear()

    return {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
      "velocity_estimator": mean_vel_loss,
    }
