"""RSL-RL configurations for CReF actor, critic, PPO algorithm, and runner."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Tuple

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class CReFActorCfg(RslRlModelCfg):
  """Configuration for CReFActorModel (policy + auxiliary velocity estimator)."""

  class_name: str = "cref_mjlab.rl.actor:CReFActorModel"
  hidden_dims: Tuple[int, ...] = (512, 256, 128)
  activation: str = "elu"
  obs_normalization: bool = True
  distribution_cfg: dict | None = field(
    default_factory=lambda: {
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    }
  )
  proprio_obs_key: str = "proprio"
  depth_obs_key: str = "depth"
  token_dim: int = 128
  num_heads: int = 4
  use_pos_embed: bool = True
  depth_compressor_dim: int = 32
  est_hidden_dim: int = 128
  proprio_hidden_dim: int = 128
  gru_hidden_dim: int = 256
  detach_estimator: bool = True
  ablation: Literal["full", "no_cross_attn", "no_grf", "no_highway_gate"] = "full"


@dataclass
class CReFPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO algorithm configuration augmented with velocity estimator L2 supervision."""

  class_name: str = "cref_mjlab.rl.ppo:CReFPPO"
  num_learning_epochs: int = 5
  num_mini_batches: int = 4
  learning_rate: float = 1e-3
  schedule: Literal["adaptive", "fixed"] = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  entropy_coef: float = 0.002
  desired_kl: float = 0.02
  min_learning_rate: float = 5e-5
  max_grad_norm: float = 1.0
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  use_mixed_precision: bool = True
  mixed_precision_dtype: Literal["float16", "bfloat16"] = "float16"
  micro_batch_target_frames: int = 12288
  depth_cnn_chunk_size: int = 512
  backbone_compile_mode: str | None = "default"
  check_rollout_finite: bool = True
  vel_estimator_loss_coef: float = 1.0
  vel_obs_key: str = "priv_base_lin_vel"


@dataclass
class CReFRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Runner configuration for CReF depth-conditioned locomotion."""

  seed: int = 42
  num_steps_per_env: int = 24
  max_iterations: int = 20000
  save_interval: int = 200
  experiment_name: str = "cref_g1"
  logger: str = "tensorboard"
  wandb_project: str = "cref-mjlab"
  upload_model: bool = False
  check_for_nan: bool = False
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {
      "actor": ("proprio", "depth"),
      "critic": ("critic",),
    }
  )
  actor: RslRlModelCfg = field(default_factory=CReFActorCfg)
  critic: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      class_name="MLPModel",
    )
  )
  algorithm: RslRlPpoAlgorithmCfg = field(default_factory=CReFPpoAlgorithmCfg)


def make_cref_rl_cfg(
  ablation: Literal["full", "no_cross_attn", "no_grf", "no_highway_gate"] = "full",
  run_name: str = "",
) -> CReFRunnerCfg:
  """Build a CReFRunnerCfg for a given architectural ablation."""
  load_run = f".*_{re.escape(run_name)}$" if run_name else ".*"
  return CReFRunnerCfg(
    run_name=run_name,
    load_run=load_run,
    actor=CReFActorCfg(ablation=ablation),
  )
