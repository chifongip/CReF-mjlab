"""CReF neural architecture, custom PPO with velocity estimation loss, and runner."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_EXPORTS: dict[str, tuple[str, str, bool]] = {
  "CReFActorModel": ("cref_mjlab.rl.actor", "CReFActorModel", False),
  "CReFActorCfg": ("cref_mjlab.rl.config", "CReFActorCfg", True),
  "CReFPpoAlgorithmCfg": ("cref_mjlab.rl.config", "CReFPpoAlgorithmCfg", True),
  "CReFRunnerCfg": ("cref_mjlab.rl.config", "CReFRunnerCfg", True),
  "make_cref_rl_cfg": ("cref_mjlab.rl.config", "make_cref_rl_cfg", True),
  "make_eval_env_and_actor": ("cref_mjlab.rl.eval_utils", "make_eval_env_and_actor", False),
  "quat_to_roll_pitch": ("cref_mjlab.rl.eval_utils", "quat_to_roll_pitch", False),
  "CrossModalAttention": ("cref_mjlab.rl.modules", "CrossModalAttention", False),
  "DepthCompressor": ("cref_mjlab.rl.modules", "DepthCompressor", False),
  "DepthTokenizer": ("cref_mjlab.rl.modules", "DepthTokenizer", False),
  "GatedResidualFusion": ("cref_mjlab.rl.modules", "GatedResidualFusion", False),
  "ProprioTokenizer": ("cref_mjlab.rl.modules", "ProprioTokenizer", False),
  "RecurrentFusion": ("cref_mjlab.rl.modules", "RecurrentFusion", False),
  "ResidualMLPBlock": ("cref_mjlab.rl.modules", "ResidualMLPBlock", False),
  "VelocityEstimator": ("cref_mjlab.rl.modules", "VelocityEstimator", False),
  "CReFPPO": ("cref_mjlab.rl.ppo", "CReFPPO", False),
  "CReFOnPolicyRunner": ("cref_mjlab.rl.runner", "CReFOnPolicyRunner", True),
}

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


def __getattr__(name: str) -> Any:
  entry = _EXPORTS.get(name)
  if entry is None:
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
  module_name, attr_name, needs_mjlab = entry
  if needs_mjlab:
    # Ensure mjlab task entry-point registration finishes before importing config/runner.
    importlib.import_module("mjlab")
  module = importlib.import_module(module_name)
  value = getattr(module, attr_name)
  globals()[name] = value
  return value
