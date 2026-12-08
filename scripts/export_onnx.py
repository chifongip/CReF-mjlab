"""Export a trained CReF-mjlab checkpoint (.pt) to a deterministic ONNX model for sim2sim.

Usage::

    uv run python scripts/export_onnx.py --checkpoint logs/.../model_20000.pt --output model.onnx
    uv run python scripts/export_onnx.py --checkpoint model.pt --output model.onnx --ablation no_grf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict

from cref_mjlab.rl.actor import CReFActorModel

TASK_ABLATION_MAP: dict[str, str] = {
  "CReF-G1-Full": "full",
  "CReF-G1-NoCrossAttn": "no_cross_attn",
  "CReF-G1-NoGRF": "no_grf",
  "CReF-G1-NoHighwayGate": "no_highway_gate",
  "CReF-G1-FCQR": "full",
  "CReF-G1-Flat": "full",
}


def build_actor_from_checkpoint(
  checkpoint_path: Path,
  ablation: str = "full",
  obs_normalization: bool = True,
) -> CReFActorModel:
  """Construct a CPU CReFActorModel and load weights from a full or playback checkpoint."""
  loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
  state_dict = loaded.get("actor_state_dict", loaded)
  # Strip torch.compile prefixes and training-only auxiliary terrain reconstruction weights
  # (unused during deterministic rollout and ONNX inference).
  cleaned = {
    k.removeprefix("_orig_mod."): v
    for k, v in state_dict.items()
    if not k.removeprefix("_orig_mod.").startswith("terrain_recon_head.")
  }

  dummy_obs = TensorDict(
    {
      "proprio": torch.zeros(1, 54, dtype=torch.float32),
      "depth": torch.zeros(1, 1, 48, 64, dtype=torch.float32),
    },
    batch_size=[1],
  )
  actor = CReFActorModel(
    obs=dummy_obs,
    obs_groups={"actor": ["proprio", "depth"]},
    obs_set="actor",
    output_dim=15,
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=obs_normalization,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
    ablation=ablation,  # type: ignore[arg-type]
  )
  actor.load_state_dict(cleaned, strict=True)
  actor.eval()
  return actor


def export_actor_to_onnx(actor: CReFActorModel, output_path: Path, opset_version: int = 18) -> None:
  """Export ``CReFActorModel`` to ONNX and verify numerical parity with ONNX Runtime."""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  actor.eval()
  onnx_model = actor.as_onnx()
  onnx_model.eval()
  dummy = onnx_model.get_dummy_inputs()

  torch.onnx.export(
    onnx_model,
    dummy,
    str(output_path),
    export_params=True,
    opset_version=opset_version,
    input_names=onnx_model.input_names,
    output_names=onnx_model.output_names,
    dynamo=False,
  )

  # Verify numerical parity between PyTorch and ONNX Runtime.
  rng = torch.Generator().manual_seed(0)
  test_inputs = (
    torch.randn(1, actor.proprio_dim, generator=rng),
    torch.rand(1, *actor.depth_shape, generator=rng) - 0.5,
    torch.randn(1, 1, actor.gru_hidden_dim, generator=rng),
    torch.randn(1, 1, actor.est_hidden_dim, generator=rng),
    torch.randn(1, 1, actor.est_hidden_dim, generator=rng),
  )
  with torch.no_grad():
    pt_outputs = onnx_model(*test_inputs)

  session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
  ort_inputs = {
    name: tensor.numpy()
    for name, tensor in zip(onnx_model.input_names, test_inputs, strict=True)
  }
  ort_outputs = session.run(onnx_model.output_names, ort_inputs)
  max_err = max(
    float(np.abs(pt.numpy() - ort_arr).max())
    for pt, ort_arr in zip(pt_outputs, ort_outputs, strict=True)
  )
  if max_err > 1e-4:
    raise RuntimeError(f"ONNX parity check failed: max abs error {max_err:.3e} > 1e-4")
  print(f"Exported {output_path} (ONNX Runtime parity max_abs_err={max_err:.2e})")


def main() -> None:
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("--checkpoint", type=Path, required=True, help="Path to CReF .pt checkpoint")
  ap.add_argument("--output", type=Path, required=True, help="Output .onnx path")
  ap.add_argument(
    "--task",
    choices=tuple(TASK_ABLATION_MAP),
    default=None,
    help="Optional registered task ID to infer the actor ablation",
  )
  ap.add_argument(
    "--ablation",
    choices=("full", "no_cross_attn", "no_grf", "no_highway_gate"),
    default=None,
    help="Actor architectural ablation (overrides --task)",
  )
  ap.add_argument("--no-obs-norm", action="store_true", help="Disable actor proprio obs normalizer")
  ap.add_argument("--opset", type=int, default=18, help="ONNX opset version (default: 18)")
  args = ap.parse_args()

  ablation = args.ablation or (TASK_ABLATION_MAP[args.task] if args.task else "full")
  actor = build_actor_from_checkpoint(
    args.checkpoint,
    ablation=ablation,
    obs_normalization=not args.no_obs_norm,
  )
  export_actor_to_onnx(actor, args.output, opset_version=args.opset)


if __name__ == "__main__":
  main()
