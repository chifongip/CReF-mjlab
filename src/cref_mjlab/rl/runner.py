"""Custom MJLab OnPolicyRunner for CReF training, playback checkpoints, and ONNX export."""

from __future__ import annotations

import torch
from mjlab.rl import MjlabOnPolicyRunner


class CReFOnPolicyRunner(MjlabOnPolicyRunner):
  """On-policy runner supporting full training checkpoints and actor-only playback checkpoints."""

  export_onnx_on_save: bool = False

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
    effective_map_location = self.device if map_location is None else map_location
    loaded_dict = torch.load(path, map_location=effective_map_location, weights_only=False)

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
