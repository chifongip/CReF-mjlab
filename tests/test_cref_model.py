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


def _make_actor(
  ablation: str = "full",
  detach_estimator: bool = True,
  obs_normalization: bool = False,
  use_pos_embed: bool = True,
) -> CReFActorModel:
  obs = _make_dummy_obs(4)
  obs_groups = {"actor": ["proprio", "depth"], "critic": ["critic"]}
  return CReFActorModel(
    obs=obs,
    obs_groups=obs_groups,
    obs_set="actor",
    output_dim=15,
    obs_normalization=obs_normalization,
    use_pos_embed=use_pos_embed,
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
  assert actor.latent_dim == 256
  assert actor.last_highway_gate is not None and actor.last_highway_gate.shape == (
    6,
    actor.latent_dim,
  )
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


@pytest.mark.parametrize("obs_normalization", [False, True])
def test_onnx_export_and_runtime_parity(tmp_path: Path, obs_normalization: bool) -> None:
  actor = _make_actor("full", obs_normalization=obs_normalization)
  if obs_normalization:
    actor.update_normalization(_make_dummy_obs(16))
  actor.eval()
  onnx_model = actor.as_onnx()
  onnx_model.eval()
  onnx_path = tmp_path / f"cref_actor_norm_{int(obs_normalization)}.onnx"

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


@pytest.mark.parametrize("ablation", ["full", "no_cross_attn"])
def test_temporal_depth_deduplication_forward_and_gradient_parity(ablation: str) -> None:
  """Verify deduplicated 20Hz-in-50Hz batch forward and backward match naive encoding."""
  torch.manual_seed(7)
  actor = _make_actor(ablation=ablation, detach_estimator=True)
  actor.train()

  t_steps, b_envs = 10, 3
  proprio_raw = torch.randn(t_steps, b_envs, 54)
  # Repeat depth frames every 2-3 steps (simulating 20 Hz depth at 50 Hz control).
  depth_raw = torch.empty(t_steps, b_envs, 1, 48, 64)
  cur = torch.rand(b_envs, 1, 48, 64) - 0.5
  for t in range(t_steps):
    if t in (0, 3, 5, 8):
      cur = torch.rand(b_envs, 1, 48, 64) - 0.5
    depth_raw[t] = cur

  dones = torch.zeros(t_steps, b_envs, 1)
  dones[4, 1, 0] = 1.0
  dones[6, 2, 0] = 1.0
  obs_td = TensorDict({"proprio": proprio_raw, "depth": depth_raw}, batch_size=[t_steps, b_envs])
  td, masks = split_and_pad_trajectories(obs_td, dones)
  proprio = td["proprio"]
  depth = td["depth"]
  n_traj = proprio.shape[1]

  h_gru = torch.randn(1, n_traj, actor.gru_hidden_dim)
  h_est = torch.randn(1, n_traj, actor.est_hidden_dim)
  c_est = torch.randn(1, n_traj, actor.est_hidden_dim)

  # 1. Deduplicated path (production get_latent).
  actor.zero_grad(set_to_none=True)
  y_dedup = actor.get_latent(td, masks=masks, hidden_state=(h_gru, h_est, c_est))
  v_dedup = actor.last_vel_pred
  assert v_dedup is not None
  loss_dedup = (actor.mlp(y_dedup).pow(2)).mean() + (v_dedup.pow(2)).mean()
  loss_dedup.backward()
  grads_dedup = {
    name: p.grad.detach().clone()
    for name, p in actor.named_parameters()
    if p.grad is not None
  }

  # 2. Naive reference path encoding every valid frame independently without deduplication.
  actor.zero_grad(set_to_none=True)
  total = t_steps * n_traj
  flat_mask = masks.reshape(-1)
  valid_idx = torch.nonzero(flat_mask, as_tuple=True)[0]
  p_val = actor.obs_normalizer(proprio.reshape(total, -1)[valid_idx])
  d_val = depth.reshape(total, *actor.depth_shape)[valid_idx]
  df_val = actor.depth_compressor(d_val)
  p_pad = p_val.new_zeros((total, p_val.shape[-1]))
  p_pad[valid_idx] = p_val
  df_pad = df_val.new_zeros((total, df_val.shape[-1]))
  df_pad[valid_idx] = df_val
  v_seq = actor.velocity_estimator.forward_sequence(
    p_pad.view(t_steps, n_traj, -1),
    df_pad.view(t_steps, n_traj, -1),
    (h_est, c_est),
  )
  v_val = v_seq.reshape(total, 3)[valid_idx]
  z_d = actor.depth_tokenizer(d_val)
  e_p = actor.proprio_tokenizer(p_val, v_val.detach())
  if actor.cross_attn is not None:
    x_val = actor.cross_attn(e_p, z_d)
  else:
    assert actor.depth_ln_ablation is not None
    x_val = torch.cat([e_p, actor.depth_ln_ablation(z_d).mean(dim=1)], dim=-1)
  f_val = actor.fusion(x_val)
  f_pad = f_val.new_zeros((total, f_val.shape[-1]))
  f_pad[valid_idx] = f_val
  y_seq, _ = actor.recurrent_fusion.forward_sequence(f_pad.view(t_steps, n_traj, -1), h_gru)
  from rsl_rl.utils import unpad_trajectories

  y_ref = unpad_trajectories(y_seq, masks)
  v_ref = unpad_trajectories(v_seq, masks)
  loss_ref = (actor.mlp(y_ref).pow(2)).mean() + (v_ref.pow(2)).mean()
  loss_ref.backward()

  assert torch.allclose(y_dedup, y_ref, atol=1e-5)
  assert torch.allclose(v_dedup, v_ref, atol=1e-5)
  for name, p in actor.named_parameters():
    if name in grads_dedup:
      assert p.grad is not None
      assert torch.allclose(grads_dedup[name], p.grad, atol=1e-5, rtol=1e-4), (
        f"Gradient mismatch on {name}: max diff={(grads_dedup[name] - p.grad).abs().max()}"
      )


@pytest.mark.parametrize("ablation", ["full", "no_cross_attn"])
def test_rollout_depth_cache_parity_and_invalidation(ablation: str) -> None:
  """Verify inference rollout cache matches uncached stepping across repeats & resets."""
  torch.manual_seed(11)
  actor = _make_actor(ablation=ablation)
  actor.eval()

  b_envs = 5
  depth_a = torch.rand(b_envs, 1, 48, 64) - 0.5
  depth_b = depth_a.clone()
  depth_b[[1, 4]] = torch.rand(2, 1, 48, 64) - 0.5

  h_gru, h_est, c_est = None, None, None
  actor.reset()
  with torch.inference_mode():
    for step_idx, depth_t in enumerate((depth_a, depth_a, depth_b, depth_b)):
      proprio_t = torch.randn(b_envs, 54)
      obs_t = TensorDict({"proprio": proprio_t, "depth": depth_t}, batch_size=[b_envs])
      act_cached = actor(obs_t, stochastic_output=False)
      vel_cached = actor.last_vel_pred
      assert vel_cached is not None

      est_state = (h_est, c_est) if h_est is not None and c_est is not None else None
      y_ref, (h_gru, h_est, c_est), vel_ref, _ = actor._forward_step_stateless(
        proprio=proprio_t, depth=depth_t, h_gru=h_gru, est_state=est_state
      )
      act_ref = actor.distribution.deterministic_output(actor.mlp(y_ref))
      assert torch.allclose(act_cached, act_ref, atol=1e-5)
      assert torch.allclose(vel_cached, vel_ref, atol=1e-5)

      if step_idx == 1:
        dones = torch.tensor([1, 0, 1, 0, 0])
        actor.reset(dones=dones)
        mask = ~dones.bool().view(1, -1, 1)
        h_gru = h_gru * mask
        h_est = h_est * mask
        c_est = c_est * mask

  # Invalidate after mutating weights and confirm cache reflects updated weights.
  with torch.no_grad():
    assert actor.depth_tokenizer.pos_embed is not None
    actor.depth_tokenizer.pos_embed.add_(0.25)
  actor.invalidate_rollout_cache()
  with torch.inference_mode():
    proprio_t = torch.randn(b_envs, 54)
    obs_t = TensorDict({"proprio": proprio_t, "depth": depth_b}, batch_size=[b_envs])
    act_cached = actor(obs_t, stochastic_output=False)
    y_ref, _, _, _ = actor._forward_step_stateless(
      proprio=proprio_t, depth=depth_b, h_gru=h_gru, est_state=(h_est, c_est)
    )
    act_ref = actor.distribution.deterministic_output(actor.mlp(y_ref))
    assert torch.allclose(act_cached, act_ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 test")
def test_bf16_mixed_precision_fp32_head_and_finiteness() -> None:
  """Verify BF16 autocast keeps policy output/distribution in FP32 with finite gradients."""
  actor = _make_actor("full").to("cuda:0")
  t_steps, n_traj = 6, 4
  td = TensorDict(
    {
      "proprio": torch.randn(t_steps, n_traj, 54, device="cuda:0"),
      "depth": torch.rand(t_steps, n_traj, 1, 48, 64, device="cuda:0") - 0.5,
    },
    batch_size=[t_steps, n_traj],
  )
  masks = torch.ones(t_steps, n_traj, dtype=torch.bool, device="cuda:0")
  h = (
    torch.zeros(1, n_traj, actor.gru_hidden_dim, device="cuda:0"),
    torch.zeros(1, n_traj, actor.est_hidden_dim, device="cuda:0"),
    torch.zeros(1, n_traj, actor.est_hidden_dim, device="cuda:0"),
  )
  with torch.amp.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
    act = actor(td, masks=masks, hidden_state=h, stochastic_output=True)
  assert act.dtype == torch.float32
  assert all(p.dtype == torch.float32 for p in actor.output_distribution_params)
  logp = actor.get_output_log_prob(act.detach())
  assert logp.dtype == torch.float32
  assert actor.last_vel_pred is not None
  loss = (-logp).mean() + actor.last_vel_pred.float().pow(2).mean()
  loss.backward()
  for p in actor.parameters():
    if p.grad is not None:
      assert torch.isfinite(p.grad).all()


def test_depth_tokenizer_pos_embed_toggle() -> None:
  actor_with = _make_actor("full", use_pos_embed=True)
  assert actor_with.depth_tokenizer.pos_embed is not None
  assert actor_with.depth_tokenizer.pos_embed.shape == (1, 48, 128)

  actor_without = _make_actor("full", use_pos_embed=False)
  assert actor_without.depth_tokenizer.pos_embed is None
  act = actor_without(_make_dummy_obs(3), stochastic_output=False)
  assert act.shape == (3, 15)


def test_terrain_recon_head_checkpoint_cross_loading_and_onnx_export(tmp_path) -> None:
  import importlib.util
  from pathlib import Path

  obs_with = TensorDict(
    {
      "proprio": torch.zeros(2, 54, dtype=torch.float32),
      "depth": torch.zeros(2, 1, 48, 64, dtype=torch.float32),
      "priv_terrain_scan": torch.zeros(2, 187, dtype=torch.float32),
    },
    batch_size=[2],
  )
  actor_with = CReFActorModel(
    obs=obs_with,
    obs_groups={"actor": ["proprio", "depth"]},
    obs_set="actor",
    output_dim=15,
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=True,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  )
  assert actor_with.terrain_recon_head is not None
  assert actor_with.terrain_recon_dim == 187

  actor_without = CReFActorModel(
    obs=_make_dummy_obs(2),
    obs_groups={"actor": ["proprio", "depth"]},
    obs_set="actor",
    output_dim=15,
    hidden_dims=(512, 256, 128),
    activation="elu",
    obs_normalization=True,
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  )
  assert actor_without.terrain_recon_head is None

  # Cross-load new checkpoint (with terrain_recon_head) -> inference actor (without head).
  actor_without.load_state_dict(actor_with.state_dict(), strict=True)
  # Cross-load legacy checkpoint (without terrain_recon_head) -> new actor (with head).
  actor_with.load_state_dict(actor_without.state_dict(), strict=True)
  # Genuine unexpected/missing policy keys must still fail strictly.
  bad_sd = dict(actor_without.state_dict())
  bad_sd["bogus_weight"] = torch.zeros(1)
  with pytest.raises(RuntimeError, match="Unexpected key"):
    actor_without.load_state_dict(bad_sd, strict=True)

  # Verify scripts/export_onnx.py exports checkpoints containing terrain_recon_head cleanly.
  ckpt_path = tmp_path / "model_with_recon.pt"
  onnx_path = tmp_path / "model_with_recon.onnx"
  torch.save({"actor_state_dict": actor_with.state_dict()}, ckpt_path)

  spec = importlib.util.spec_from_file_location(
    "export_onnx", Path(__file__).resolve().parents[1] / "scripts" / "export_onnx.py"
  )
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  exported_actor = mod.build_actor_from_checkpoint(ckpt_path, ablation="full")
  assert exported_actor.terrain_recon_head is None
  mod.export_actor_to_onnx(exported_actor, onnx_path)
  assert onnx_path.exists()
