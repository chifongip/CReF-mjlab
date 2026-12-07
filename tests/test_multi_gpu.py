"""Unit tests for multi-GPU parameter broadcast, gradient reduction, and checkpoint loading."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from cref_mjlab.rl import CReFActorModel, CReFOnPolicyRunner, CReFPPO
from cref_mjlab.rl.ppo import _flatten_tensor_for_comm


def _make_dummy_obs(batch_size: int, device: str = "cpu") -> TensorDict:
  return TensorDict(
    {
      "proprio": torch.randn(batch_size, 54, device=device),
      "depth": torch.rand(batch_size, 1, 48, 64, device=device) - 0.5,
      "critic": torch.randn(batch_size, 244, device=device),
      "priv_base_lin_vel": torch.randn(batch_size, 3, device=device),
    },
    batch_size=[batch_size],
  )


def _make_ppo(
  device: str = "cpu",
  multi_gpu_cfg: dict | None = None,
  grad_reduce_bucket_mb: float = 25.0,
) -> CReFPPO:
  obs = _make_dummy_obs(4, device=device)
  obs_groups = {"actor": ["proprio", "depth"], "critic": ["critic"]}
  actor = CReFActorModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="actor",
    output_dim=15,
    obs_normalization=True,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  ).to(device)
  critic = MLPModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="critic",
    output_dim=1,
    hidden_dims=(64, 32),
    activation="elu",
    obs_normalization=True,
  ).to(device)
  storage = RolloutStorage("rl", 4, 4, obs, [15], device)
  return CReFPPO(
    actor=actor,
    critic=critic,
    storage=storage,
    device=device,
    multi_gpu_cfg=multi_gpu_cfg,
    grad_reduce_bucket_mb=grad_reduce_bucket_mb,
  )


def test_flatten_tensor_for_comm_preserves_channels_last_zero_copy() -> None:
  t = torch.randn(8, 4, 3, 3).to(memory_format=torch.channels_last)
  assert not t.is_contiguous()
  assert t.is_contiguous(memory_format=torch.channels_last)

  flat, needs_copy_back = _flatten_tensor_for_comm(t)
  assert flat.is_contiguous()
  assert flat.ndim == 1 and flat.numel() == t.numel()
  assert not needs_copy_back

  # In-place write to flat updates the channels_last tensor directly without changing layout.
  flat.mul_(2.0)
  assert t.is_contiguous(memory_format=torch.channels_last)
  assert torch.allclose(flat, t.permute(0, 2, 3, 1).view(-1))


def test_flatten_tensor_for_comm_handles_arbitrary_non_contiguous() -> None:
  base = torch.randn(4, 6)
  strided = base[:, ::2]
  assert not strided.is_contiguous()

  flat, needs_copy_back = _flatten_tensor_for_comm(strided)
  assert flat.is_contiguous()
  assert needs_copy_back
  flat.add_(1.0)
  strided.copy_(flat.view_as(strided))
  assert torch.allclose(strided, flat.view_as(strided))


@pytest.mark.parametrize("bucket_mb", [25.0, 0.001])
def test_reduce_and_broadcast_channels_last_conv_weights(bucket_mb: float) -> None:
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  ppo = _make_ppo(
    device=device,
    multi_gpu_cfg={"global_rank": 0, "local_rank": 0, "world_size": 2},
    grad_reduce_bucket_mb=bucket_mb,
  )
  # Ensure channels_last is exercised even on CPU-only environments.
  ppo.actor.depth_tokenizer.to(memory_format=torch.channels_last)
  ppo.actor.depth_compressor.to(memory_format=torch.channels_last)

  conv_w = ppo.actor.depth_tokenizer.conv[2].weight
  assert conv_w.is_contiguous(memory_format=torch.channels_last)
  assert not conv_w.is_contiguous()

  # Run a forward+backward pass so Conv2d weight gradients are channels_last.
  obs = _make_dummy_obs(4, device=device)
  act = ppo.actor(obs, stochastic_output=True)
  log_prob = ppo.actor.get_output_log_prob(act.detach())
  val = ppo.critic(obs)
  loss = -log_prob.mean() + val.pow(2).mean() + ppo.actor.last_vel_pred.pow(2).mean()  # type: ignore[union-attr]
  loss.backward()

  assert conv_w.grad is not None
  assert conv_w.grad.is_contiguous(memory_format=torch.channels_last)
  orig_grad = conv_w.grad.clone()

  def _fake_all_reduce(tensor: torch.Tensor, op=None) -> None:
    assert tensor.is_contiguous()
    # Simulate 2 ranks with identical gradients summed together (sum = 2 * grad).
    tensor.mul_(2.0)

  def _fake_broadcast(tensor: torch.Tensor, src: int = 0) -> None:
    assert tensor.is_contiguous()
    assert src == 0

  with (
    patch("torch.distributed.all_reduce", side_effect=_fake_all_reduce),
    patch("torch.distributed.broadcast", side_effect=_fake_broadcast),
  ):
    ppo.reduce_parameters()
    ppo.broadcast_parameters()

  assert conv_w.grad.is_contiguous(memory_format=torch.channels_last)
  assert torch.allclose(conv_w.grad, orig_grad, atol=1e-6)


def _gloo_worker(rank: int, world_size: int, init_file: str) -> None:
  dist.init_process_group(
    backend="gloo",
    init_method=f"file://{init_file}",
    rank=rank,
    world_size=world_size,
  )
  try:
    torch.manual_seed(100 + rank)
    ppo = _make_ppo(
      device="cpu",
      multi_gpu_cfg={"global_rank": rank, "local_rank": rank, "world_size": world_size},
    )
    # Force channels_last on both ranks to verify real collective sync on NHWC tensors.
    ppo.actor.depth_tokenizer.to(memory_format=torch.channels_last)
    ppo.actor.depth_compressor.to(memory_format=torch.channels_last)

    # 1. Broadcast parameters from rank 0 -> both ranks must match bit-for-bit.
    ppo.broadcast_parameters()
    conv_w = ppo.actor.depth_tokenizer.conv[2].weight
    assert conv_w.is_contiguous(memory_format=torch.channels_last)

    w_gather = [torch.empty_like(conv_w.contiguous()) for _ in range(world_size)]
    dist.all_gather(w_gather, conv_w.contiguous())
    assert torch.equal(w_gather[0], w_gather[1])

    # 2. Assign rank-specific gradients (rank 0: +1, rank 1: +3 -> mean = +2).
    for p in ppo.actor.parameters():
      if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
        p.grad = torch.full_like(p, float(1 + 2 * rank), memory_format=torch.channels_last)
      else:
        p.grad = torch.full_like(p, float(1 + 2 * rank))
    for p in ppo.critic.parameters():
      p.grad = torch.full_like(p, float(1 + 2 * rank))

    ppo.reduce_parameters()
    assert conv_w.grad is not None
    assert conv_w.grad.is_contiguous(memory_format=torch.channels_last)
    assert torch.allclose(conv_w.grad, torch.full_like(conv_w.grad, 2.0))
  finally:
    dist.destroy_process_group()


def test_two_process_gloo_broadcast_and_reduce_channels_last(tmp_path: Path) -> None:
  init_file = str(tmp_path / "dist_init")
  mp.spawn(_gloo_worker, args=(2, init_file), nprocs=2, join=True)


def test_runner_load_defaults_map_location_to_self_device(tmp_path: Path) -> None:
  """When map_location is omitted (e.g. multi-GPU resume), load onto self.device."""
  ckpt_path = tmp_path / "model.pt"
  torch.save({"actor_state_dict": {}, "iter": 7, "infos": None}, ckpt_path)

  captured: dict[str, object] = {}
  orig_load = torch.load

  def _spy_load(path, *args, **kwargs):
    captured["map_location"] = kwargs.get("map_location")
    kwargs["map_location"] = "cpu"
    return orig_load(path, *args, **kwargs)

  runner = object.__new__(CReFOnPolicyRunner)
  runner.device = "cuda:1"
  runner.current_learning_iteration = 0
  runner.env = SimpleNamespace(unwrapped=SimpleNamespace(common_step_counter=0))
  runner.alg = SimpleNamespace(
    load=lambda loaded_dict, load_cfg, strict: True,
    actor=SimpleNamespace(
      invalidate_rollout_cache=lambda: None,
      reset=lambda: None,
    ),
  )

  with patch("torch.load", side_effect=_spy_load):
    runner.load(str(ckpt_path))

  assert captured["map_location"] == "cuda:1"
  assert runner.current_learning_iteration == 7
