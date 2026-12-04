"""Custom MJLab OnPolicyRunner for CReF training, playback checkpoints, and ONNX export."""

from __future__ import annotations

import torch
from mjlab.rl import MjlabOnPolicyRunner

from cref_mjlab.sensors.selective_sense import install_selective_depth_runtime


class CReFOnPolicyRunner(MjlabOnPolicyRunner):
  """On-policy runner supporting full training checkpoints and actor-only playback checkpoints."""

  export_onnx_on_save: bool = False

  def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
    super().__init__(env, train_cfg, log_dir=log_dir, device=device)
    unwrapped = getattr(self.env, "unwrapped", None)
    if unwrapped is not None and hasattr(unwrapped, "observation_manager"):
      depth_term = install_selective_depth_runtime(unwrapped)
      if depth_term is not None and hasattr(self.alg, "attach_depth_obs_term"):
        self.alg.attach_depth_obs_term(depth_term)

  def save_playback_checkpoint(self, path: str, infos: dict | None = None) -> None:
    """Save a lightweight actor-only checkpoint for playback and evaluation."""
    raw_actor = getattr(self.alg, "_raw_actor", self.alg.actor)
    saved_dict = {
      "actor_state_dict": raw_actor.state_dict(),
      "iter": self.current_learning_iteration,
      "infos": infos,
    }
    torch.save(saved_dict, path)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict | None:
    """Load a full training checkpoint or actor-only playback checkpoint.

    Extends ``MjlabOnPolicyRunner.load`` to:
    1. Support actor-only playback checkpoints without critic, optimizer, or infos keys.
    2. Preserve ``common_step_counter`` during actor-only playback (avoiding a spurious
       step-counter jump in ``DepthObservationTerm``) while restoring it on full resume.
    3. Reset CReF recurrent hidden states and invalidate the rollout depth cache
       whenever actor weights are loaded or hot-swapped.
    """
    loaded_dict = torch.load(path, map_location=map_location, weights_only=False)

    effective_load_cfg = load_cfg
    if effective_load_cfg is None and (
      "critic_state_dict" not in loaded_dict or "optimizer_state_dict" not in loaded_dict
    ):
      effective_load_cfg = {
        "actor": True,
        "iteration": "iter" in loaded_dict,
      }

    load_iteration = self.alg.load(loaded_dict, effective_load_cfg, strict)
    if load_iteration and "iter" in loaded_dict:
      self.current_learning_iteration = loaded_dict["iter"]

    infos = loaded_dict.get("infos")
    restore_env_state = effective_load_cfg is None or bool(
      effective_load_cfg.get("iteration", False)
    )
    if restore_env_state and infos and "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]

    if effective_load_cfg is None or effective_load_cfg.get("actor", False):
      if hasattr(self.alg.actor, "invalidate_rollout_cache"):
        self.alg.actor.invalidate_rollout_cache()
      self.alg.actor.reset()

    return infos
