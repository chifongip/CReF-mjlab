"""CReF neural architecture, custom PPO with velocity estimation loss, and runner."""

from cref_mjlab.rl.actor import CReFActorModel
from cref_mjlab.rl.config import (
  CReFActorCfg,
  CReFPpoAlgorithmCfg,
  CReFRunnerCfg,
  make_cref_rl_cfg,
)
from cref_mjlab.rl.eval_utils import make_eval_env_and_actor, quat_to_roll_pitch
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
from cref_mjlab.rl.ppo import CReFPPO
from cref_mjlab.rl.runner import CReFOnPolicyRunner

__all__ = [
  "CReFActorCfg",
  "CReFActorModel",
  "CReFOnPolicyRunner",
  "CReFPPO",
  "CReFPpoAlgorithmCfg",
  "CReFRunnerCfg",
  "CrossModalAttention",
  "DepthCompressor",
  "DepthTokenizer",
  "GatedResidualFusion",
  "ProprioTokenizer",
  "RecurrentFusion",
  "ResidualMLPBlock",
  "VelocityEstimator",
  "make_cref_rl_cfg",
  "make_eval_env_and_actor",
  "quat_to_roll_pitch",
]
