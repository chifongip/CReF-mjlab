"""Tests for CReFActorModel: shapes, rollout-vs-batched parity, ablations, ONNX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from rsl_rl.utils import split_and_pad_trajectories
from tensordict import TensorDict

from cref_mjlab.rl import CReFActorModel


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


def _make_actor(ablation: str = "full", detach_estimator: bool = True) -> CReFActorModel:
  obs = _make_dummy_obs(4)
  obs_groups = {"actor": ["proprio", "depth"], "critic": ["critic"]}
  return CReFActorModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="actor",
    output_dim=15,
    detach_estimator=detach_estimator,
    ablation=ablation,  # type: ignore[arg-type]
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  )


def test_cross_modal_attention_single_qkv_projection() -> None:
  actor = _make_actor("full")
  assert actor.cross_attn is not None
  assert hasattr(actor.cross_attn, "attn")
  assert not hasattr(actor.cross_attn, "wq")
  assert not hasattr(actor.cross_attn, "wk")
  assert not hasattr(actor.cross_attn, "wv")


@pytest.mark.parametrize("ablation", ["full", "no_cross_attn", "no_grf", "no_highway_gate"])
def test_all_ablation_modes_forward_and_reset(ablation: str) -> None:
  actor = _make_actor(ablation=ablation)
  obs = _make_dummy_obs(6)
  act = actor(obs, stochastic_output=False)
  assert act.shape == (6, 15)
  assert actor.last_vel_pred is not None and actor.last_vel_pred.shape == (6, 3)
  assert actor.last_highway_gate is not None and actor.last_highway_gate.shape == (6, 128)
  if ablation == "no_highway_gate":
    assert torch.allclose(actor.last_highway_gate, torch.ones_like(actor.last_highway_gate))

  h = actor.get_hidden_state()
  assert h is not None and len(h) == 3
  dones = torch.tensor([1, 0, 1, 0, 0, 0])
  actor.reset(dones=dones)
  h_after = actor.get_hidden_state()
  assert h_after is not None
  for t in h_after:
    assert torch.allclose(t[:, [0, 2], :], torch.zeros_like(t[:, [0, 2], :]))
    assert t[:, 1, :].abs().sum() > 0


def test_rollout_vs_batched_masked_equivalence() -> None:
  torch.manual_seed(0)
  actor = _make_actor("full")
  actor.eval()

  t_steps, b_envs = 6, 4
  obs_seq = []
  dones_seq = torch.zeros(t_steps, b_envs, 1)
  dones_seq[2, 1, 0] = 1.0
  dones_seq[4, 3, 0] = 1.0

  actor.reset()
  rollout_actions = []
  rollout_vels = []
  saved_h = [[], [], []]

  with torch.no_grad():
    for t in range(t_steps):
      obs_t = _make_dummy_obs(b_envs)
      obs_seq.append(obs_t)
      h = actor.get_hidden_state()
      if h is None:
        h = (
          torch.zeros(1, b_envs, actor.gru_hidden_dim),
          torch.zeros(1, b_envs, actor.est_hidden_dim),
          torch.zeros(1, b_envs, actor.est_hidden_dim),
        )
      for i in range(3):
        saved_h[i].append(h[i].clone())
      act_t = actor(obs_t, stochastic_output=False)
      assert actor.last_vel_pred is not None
      rollout_actions.append(act_t)
      rollout_vels.append(actor.last_vel_pred.clone())
      actor.reset(dones=dones_seq[t].squeeze(-1))

    # Build padded trajectory batch exactly as RolloutStorage does.
    obs_td = torch.stack(obs_seq, dim=0)
    padded_obs, masks = split_and_pad_trajectories(obs_td, dones_seq)

    dones = dones_seq.squeeze(-1)
    last_was_done = torch.zeros_like(dones, dtype=torch.bool)
    last_was_done[1:] = dones[:-1].bool()
    last_was_done[0] = True
    last_was_done = last_was_done.permute(1, 0)

    h_batch = tuple(
      torch.stack(saved_h[i], dim=0).permute(2, 0, 1, 3)[last_was_done].transpose(1, 0).contiguous()
      for i in range(3)
    )

    batched_act = actor(padded_obs, masks=masks, hidden_state=h_batch, stochastic_output=False)
    expected_act = torch.stack(rollout_actions, dim=0)
    expected_vel = torch.stack(rollout_vels, dim=0)
    assert actor.last_vel_pred is not None
    assert torch.allclose(batched_act, expected_act, atol=1e-5)
    assert torch.allclose(actor.last_vel_pred, expected_vel, atol=1e-5)


def test_gradient_isolation_when_detach_estimator_true() -> None:
  actor = _make_actor("full", detach_estimator=True)
  obs = _make_dummy_obs(4)
  act = actor(obs, stochastic_output=True)
  logp = actor.get_output_log_prob(act)
  policy_loss = (-logp).mean()
  policy_loss.backward()

  # Velocity estimator receives zero gradient from policy loss when detached.
  for p in actor.velocity_estimator.parameters():
    assert p.grad is None or torch.allclose(p.grad, torch.zeros_like(p.grad))
  # Policy modules receive non-zero gradient.
  assert any(
    p.grad is not None and p.grad.abs().sum() > 0
    for p in actor.depth_tokenizer.parameters()
  )


def test_onnx_export_and_runtime_parity(tmp_path: Path) -> None:
  actor = _make_actor("full")
  actor.eval()
  onnx_model = actor.as_onnx()
  onnx_model.eval()
  onnx_path = tmp_path / "cref_actor.onnx"

  dummy = onnx_model.get_dummy_inputs()
  torch.onnx.export(
    onnx_model,
    dummy,
    str(onnx_path),
    export_params=True,
    opset_version=18,
    input_names=onnx_model.input_names,
    output_names=onnx_model.output_names,
    dynamo=False,
  )

  inputs = (
    torch.randn(1, 54),
    torch.rand(1, 1, 48, 64) - 0.5,
    torch.randn(1, 1, actor.gru_hidden_dim),
    torch.randn(1, 1, actor.est_hidden_dim),
    torch.randn(1, 1, actor.est_hidden_dim),
  )
  with torch.no_grad():
    pt_out = onnx_model(*inputs)

  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  ort_inputs = {
    name: tensor.numpy()
    for name, tensor in zip(onnx_model.input_names, inputs, strict=True)
  }
  ort_out = sess.run(None, ort_inputs)
  for pt_t, ort_arr in zip(pt_out, ort_out, strict=True):
    assert np.allclose(pt_t.numpy(), ort_arr, atol=1e-4)
