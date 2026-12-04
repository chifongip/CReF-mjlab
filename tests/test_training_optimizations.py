"""Parity and regression tests for CReF collection and learning speed optimizations."""

from __future__ import annotations

import copy

import mujoco_warp as mjwarp
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import split_and_pad_trajectories
from tensordict import TensorDict

import cref_mjlab.tasks  # noqa: F401
from cref_mjlab.mdp.kinematics_cache import (
  get_body_lin_vel_w,
  get_body_pos_w,
  get_projected_gravity_b,
  get_root_ang_vel_b,
  get_root_lin_vel_b,
  get_root_pos_w,
  get_root_quat_w,
  get_single_body_ang_vel_w,
  get_single_body_quat_w,
  get_site_pos_w,
  get_soft_joint_pos_limits,
)
from cref_mjlab.rl.actor import CReFActorModel
from cref_mjlab.rl.ppo import CReFPPO, prepack_actor_micro_batch
from cref_mjlab.sensors import (
  LazyRayCastSensor,
  install_selective_depth_runtime,
  render_depth_selected_worlds,
)


def _make_dummy_obs(batch_size: int, device: str = "cpu") -> TensorDict:
  return TensorDict(
    {
      "proprio": torch.randn(batch_size, 54, device=device),
      "depth": torch.rand(batch_size, 1, 48, 64, device=device) - 0.5,
      "critic": torch.randn(batch_size, 244, device=device),
      "priv_base_lin_vel": torch.randn(batch_size, 3, device=device),
    },
    batch_size=[batch_size],
    device=device,
  )


def _make_actor(ablation: str = "full", device: str = "cpu") -> CReFActorModel:
  obs = _make_dummy_obs(4, device=device)
  return CReFActorModel(
    obs=obs,
    obs_groups={"actor": ["proprio", "depth"], "critic": ["critic"]},
    obs_set="actor",
    output_dim=15,
    obs_normalization=True,
    detach_estimator=True,
    ablation=ablation,  # type: ignore[arg-type]
    distribution_cfg={
      "class_name": "GaussianDistribution",
      "init_std": 1.0,
      "std_type": "scalar",
    },
  ).to(device)


@pytest.mark.parametrize("ablation", ["full", "no_cross_attn"])
@pytest.mark.parametrize("num_micro", [1, 2, 4])
def test_prepacked_microbatch_and_bucket_padding_gradient_parity(
  ablation: str, num_micro: int
) -> None:
  """Verify pre-packed micro-batch accumulation + bucket padding matches naive FP32 PPO."""
  torch.manual_seed(123)
  actor = _make_actor(ablation=ablation, device="cpu")
  actor.train()

  t_steps, b_envs = 10, 8
  proprio = torch.randn(t_steps, b_envs, 54)
  dones = torch.zeros(t_steps, b_envs, 1, dtype=torch.uint8)
  dones[2, 1, 0] = 1
  dones[5, 3, 0] = 1
  dones[6, 6, 0] = 1
  dones[1, 7, 0] = 1

  depth = torch.empty(t_steps, b_envs, 1, 48, 64)
  cur = torch.rand(b_envs, 1, 48, 64) - 0.5
  depth_changed = torch.zeros(t_steps, b_envs, dtype=torch.bool)
  for t in range(t_steps):
    if t in (0, 3, 5, 8):
      cur = torch.rand(b_envs, 1, 48, 64) - 0.5
      depth_changed[t] = True
    elif t > 0:
      resets = dones[t - 1, :, 0].bool()
      if resets.any():
        cur = cur.clone()
        cur[resets] = torch.rand(int(resets.sum()), 1, 48, 64) - 0.5
        depth_changed[t, resets] = True
    depth[t] = cur

  actions = torch.randn(t_steps, b_envs, 15)
  vel_target = torch.randn(t_steps, b_envs, 3)
  saved_h = (
    torch.randn(t_steps, 1, b_envs, actor.gru_hidden_dim),
    torch.randn(t_steps, 1, b_envs, actor.est_hidden_dim),
    torch.randn(t_steps, 1, b_envs, actor.est_hidden_dim),
  )

  # 1. Reference unchunked path using rsl_rl.utils.split_and_pad_trajectories.
  obs_td = TensorDict({"proprio": proprio, "depth": depth}, batch_size=[t_steps, b_envs])
  padded_obs, ref_masks = split_and_pad_trajectories(obs_td, dones)
  last_was_done = torch.zeros(t_steps, b_envs, dtype=torch.bool)
  last_was_done[0] = True
  last_was_done[1:] = dones[:-1, :, 0].bool()
  ref_h = tuple(
    h.permute(2, 0, 1, 3)[last_was_done.permute(1, 0)].transpose(1, 0).contiguous()
    for h in saved_h
  )

  actor.zero_grad(set_to_none=True)
  actor(padded_obs, masks=ref_masks, hidden_state=ref_h, stochastic_output=True)
  ref_logp = actor.get_output_log_prob(actions)
  ref_ent = actor.output_entropy
  ref_vel = actor.last_vel_pred
  assert ref_vel is not None
  ref_loss = (
    -ref_logp.mean()
    - 0.01 * ref_ent.mean()
    + torch.nn.functional.mse_loss(ref_vel, vel_target)
  )
  ref_loss.backward()
  ref_grads = {n: p.grad.detach().clone() for n, p in actor.named_parameters() if p.grad is not None}

  # 2. Pre-packed micro-batch path with non-trivial bucket padding (bucket_align=16)
  # and internal CNN chunking (cnn_chunk_size=16).
  actor.enable_compiled_backbone(None, cnn_chunk_size=16)
  actor.zero_grad(set_to_none=True)
  pre_logp_chunks: list[torch.Tensor] = []
  pre_vel_chunks: list[torch.Tensor] = []
  for k in range(num_micro):
    s_k = k * b_envs // num_micro
    e_k = (k + 1) * b_envs // num_micro
    w_k = (e_k - s_k) / float(b_envs)
    batch = prepack_actor_micro_batch(
      proprio_slice=proprio[:, s_k:e_k],
      depth_slice=depth[:, s_k:e_k],
      dones_slice=dones[:, s_k:e_k, 0],
      saved_h_slice=(saved_h[0][:, :, s_k:e_k], saved_h[1][:, :, s_k:e_k], saved_h[2][:, :, s_k:e_k]),
      depth_changed_slice=depth_changed[:, s_k:e_k],
      depth_dtype=torch.float32,
      use_grouped_attn=(actor.cross_attn is not None),
      bucket_align=16,
    )
    assert batch.unique_depth.shape[0] % 16 == 0
    assert batch.unique_depth.shape[0] >= batch.num_unique

    if num_micro == 1:
      assert torch.equal(batch.masks, ref_masks)
      assert torch.allclose(batch.proprio_padded, padded_obs["proprio"], atol=1e-6)
      for h_pre, h_r in zip(batch.hidden_state, ref_h, strict=True):
        assert torch.allclose(h_pre, h_r, atol=1e-6)

    actor.forward_prepacked(batch, update_distribution=True)
    logp_k = actor.get_output_log_prob(actions[:, s_k:e_k])
    ent_k = actor.output_entropy
    vel_k = actor.last_vel_pred
    assert vel_k is not None
    pre_logp_chunks.append(logp_k.detach())
    pre_vel_chunks.append(vel_k.detach())

    loss_k = (
      -logp_k.mean()
      - 0.01 * ent_k.mean()
      + torch.nn.functional.mse_loss(vel_k, vel_target[:, s_k:e_k])
    )
    (loss_k * w_k).backward()

  pre_logp = torch.cat(pre_logp_chunks, dim=1)
  pre_vel = torch.cat(pre_vel_chunks, dim=1)
  assert torch.allclose(pre_logp, ref_logp.detach(), atol=1e-5)
  assert torch.allclose(pre_vel, ref_vel.detach(), atol=1e-5)
  for name, p in actor.named_parameters():
    if name in ref_grads:
      assert p.grad is not None
      assert torch.allclose(p.grad, ref_grads[name], atol=1e-5, rtol=1e-4), (
        f"Gradient mismatch on {name} (num_micro={num_micro}): "
        f"max diff={(p.grad - ref_grads[name]).abs().max().item():.2e}"
      )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FP16/compile test")
def test_fp16_gradscaler_compiled_ppo_clean_state_dict_and_nan_check() -> None:
  """Verify FP16 + GradScaler + compiled CReFPPO preserves clean state_dict & NaN guard."""
  torch.manual_seed(0)
  device = "cuda:0"
  num_envs, t_steps = 16, 12
  obs_init = _make_dummy_obs(num_envs, device=device)
  obs_groups = {"actor": ["proprio", "depth"], "critic": ["critic"]}
  actor = _make_actor("full", device=device)
  critic = MLPModel(
    obs=obs_init,
    obs_groups=obs_groups,
    obs_set="critic",
    output_dim=1,
    hidden_dims=(128, 64),
    activation="elu",
    obs_normalization=True,
  ).to(device)
  storage = RolloutStorage("rl", num_envs, t_steps, obs_init, [15], device=device)
  ppo = CReFPPO(
    actor=actor,
    critic=critic,
    storage=storage,
    num_learning_epochs=2,
    num_mini_batches=2,
    use_mixed_precision=True,
    mixed_precision_dtype="float16",
    micro_batch_target_frames=64,
    backbone_compile_mode="default",
    check_rollout_finite=True,
    device=device,
  )

  # Fill a rollout with realistic 20 Hz depth repeats and episode dones.
  obs_cur = _make_dummy_obs(num_envs, device=device)
  with torch.inference_mode():
    for t in range(t_steps):
      ppo.act(obs_cur)
      next_obs = _make_dummy_obs(num_envs, device=device)
      if t % 3 != 0:
        next_obs["depth"] = obs_cur["depth"]
      rew = torch.randn(num_envs, device=device)
      dones = torch.zeros(num_envs, dtype=torch.long, device=device)
      if t == 5:
        dones[[2, 9]] = 1
      ppo.process_env_step(next_obs, rew, dones, {})
      obs_cur = next_obs
    ppo.compute_returns(obs_cur)

  losses = ppo.update()
  assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())

  # Compiled functions must NEVER leak _orig_mod or duplicate keys into state_dict.
  saved = ppo.save()
  assert "grad_scaler_state_dict" in saved
  for key in saved["actor_state_dict"]:
    assert "_orig_mod" not in key and "_compiled" not in key
  for key in saved["critic_state_dict"]:
    assert "_orig_mod" not in key and "_compiled" not in key

  # Checkpoint loading works both with and without grad_scaler_state_dict (legacy ckpt).
  ppo.load(saved, load_cfg=None, strict=True)
  legacy = copy.deepcopy(saved)
  legacy.pop("grad_scaler_state_dict")
  ppo.load(legacy, load_cfg=None, strict=True)

  # Batched rollout NaN check raises ValueError on injected NaN.
  with torch.inference_mode():
    for _ in range(t_steps):
      ppo.act(obs_cur)
      ppo.process_env_step(obs_cur, torch.zeros(num_envs, device=device), torch.zeros(num_envs, dtype=torch.long, device=device), {})
    ppo.compute_returns(obs_cur)
  ppo.storage.observations["proprio"][3, 4, 0] = float("nan")
  with pytest.raises(ValueError, match="NaN or Inf"):
    ppo.update()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for selective depth test")
def test_selective_depth_render_and_zfar_bit_exact_parity() -> None:
  """Verify rc.zfar=3.05m, selective per-world depth kernel, and ping-pong zero-copy obs."""
  train_cfg = load_env_cfg("CReF-G1-Full", play=False)
  train_cfg.scene.num_envs = 8
  train_cfg.scene.terrain.terrain_type = "plane"
  train_cfg.scene.terrain.terrain_generator = None
  train_cfg.terminations.pop("out_of_terrain_bounds", None)
  train_cfg.curriculum = {}

  env = ManagerBasedRlEnv(cfg=train_cfg, device="cuda:0")
  env.reset()

  ctx = env.scene.sensor_context
  assert ctx is not None
  rc = ctx.render_context
  assert rc.zfar == pytest.approx(3.05, abs=1e-4)

  # 1. Bit-exact comparison: render_depth_selected_worlds vs full mjwarp.render.
  cam = ctx.camera_sensors[0]
  assert ctx._depth_adr_np is not None
  mjwarp.refit_bvh(env.sim.wp_model, env.sim.wp_data, rc)
  mjwarp.render(env.sim.wp_model, env.sim.wp_data, rc)
  full_depth = ctx.get_depth(cam.camera_idx).clone()

  rc.depth_data.zero_()
  sel_ids = torch.tensor([1, 4, 6], dtype=torch.long, device="cuda:0")
  render_depth_selected_worlds(
    wp_model=env.sim.wp_model,
    wp_data=env.sim.wp_data,
    rc=rc,
    mujoco_cam_id=cam.camera_idx,
    depth_adr_cam=ctx._depth_adr_np[0],
    num_pixels=cam.cfg.width * cam.cfg.height,
    world_ids=sel_ids,
    wp_device=env.sim.wp_device,
  )
  sel_depth = ctx.get_depth(cam.camera_idx).clone()
  assert torch.allclose(sel_depth[sel_ids], full_depth[sel_ids], atol=1e-6)
  untouched = torch.tensor([0, 2, 3, 5, 7], dtype=torch.long, device="cuda:0")
  assert torch.equal(sel_depth[untouched], torch.zeros_like(sel_depth[untouched]))

  # 2. Ping-pong zero-copy obs safety + selective 20 Hz step parity + actor refresh hints.
  depth_term = install_selective_depth_runtime(env)
  assert depth_term is not None
  actor = _make_actor("full", device="cuda:0")
  actor.eval()
  actor.reset()

  obs, _ = env.reset()
  actions = torch.zeros(8, 15, device="cuda:0")
  prev_depth_ref = obs["depth"]
  prev_depth_snap = prev_depth_ref.clone()
  h_gru, h_est, c_est = None, None, None

  for step_idx in range(8):
    obs, _, _, _, _ = env.step(actions)
    # Previous step's depth tensor must NEVER be mutated in place by ping-pong stepping.
    assert torch.equal(prev_depth_ref, prev_depth_snap)
    assert depth_term.matches_tensor(obs["depth"])

    # Compare actor forward_rollout with refresh_hint vs uncached stateless forward.
    hint = depth_term.get_refresh_hint()
    td = TensorDict(obs, batch_size=[8])
    with torch.inference_mode():
      act_hint = actor.forward_rollout(td, stochastic_output=False, refresh_hint=hint)
      est_state = (h_est, c_est) if h_est is not None and c_est is not None else None
      y_ref, (h_gru, h_est, c_est), _, _ = actor._forward_step_stateless(
        proprio=td["proprio"], depth=td["depth"], h_gru=h_gru, est_state=est_state
      )
      act_ref = actor.distribution.deterministic_output(actor.mlp(y_ref))
      assert torch.allclose(act_hint, act_ref, atol=1e-5)

    # Trigger a partial reset on a non-20Hz step (step 1) and verify partial render parity.
    if step_idx == 0:
      env._reset_idx(torch.tensor([2, 5], dtype=torch.long, device="cuda:0"))

    prev_depth_ref = obs["depth"]
    prev_depth_snap = prev_depth_ref.clone()

  env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for lazy raycast test")
def test_lazy_raycast_subset_bit_exact_parity() -> None:
  """Verify LazyRayCastSensor is excluded from sim.sense() and subset matches full .data."""
  from cref_mjlab.terrains.config import make_cref_eval_terrain_cfg

  cfg = load_env_cfg("CReF-G1-Full", play=False)
  cfg.scene.num_envs = 8
  cfg.scene.terrain = make_cref_eval_terrain_cfg("stairs", "hard")
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum = {}

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  foot_pc = env.scene["foot_pointcloud"]
  assert isinstance(foot_pc, LazyRayCastSensor)
  assert foot_pc.requires_sensor_context is False
  assert env.scene.sensor_context is not None
  assert foot_pc not in env.scene.sensor_context.raycast_sensors

  env.sim.forward()
  env.sim.sense()

  # Compare full raycast_subset against lazy full .data.
  full_data = foot_pc.data
  n_rays = foot_pc.num_rays_per_frame
  env_ids = torch.tensor([0, 2, 2, 5, 7], dtype=torch.long, device="cuda:0")
  frame_ids = torch.tensor([0, 0, 1, 1, 0], dtype=torch.long, device="cuda:0")

  sub_hits, sub_dists, sub_fpos, sub_fquat = foot_pc.raycast_subset(env_ids, frame_ids)
  full_hits = full_data.hit_pos_w.view(8, 2, n_rays, 3)[env_ids, frame_ids]
  full_dists = full_data.distances.view(8, 2, n_rays)[env_ids, frame_ids]
  full_fpos = full_data.frame_pos_w[env_ids, frame_ids]
  full_fquat = full_data.frame_quat_w[env_ids, frame_ids]

  assert torch.allclose(sub_hits, full_hits, atol=1e-6)
  assert torch.allclose(sub_dists, full_dists, atol=1e-6)
  assert torch.allclose(sub_fpos, full_fpos, atol=1e-6)
  assert torch.allclose(sub_fquat, full_fquat, atol=1e-6)

  # Also verify ray_indices subset (used by fcqr_foothold_penalty).
  ray_idx = torch.tensor([0, 5, 17, 42, 100], dtype=torch.long, device="cuda:0")
  r_hits, r_dists, _, _ = foot_pc.raycast_subset(env_ids, frame_ids, ray_indices=ray_idx)
  assert torch.allclose(r_hits, full_hits[:, ray_idx], atol=1e-6)
  assert torch.allclose(r_dists, full_dists[:, ray_idx], atol=1e-6)
  env.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for kinematics cache test")
def test_kinematics_cache_and_fast_pd_action_parity() -> None:
  """Verify per-step kinematics cache and contiguous PD action match exact EntityData."""
  cfg = load_env_cfg("CReF-G1-Full", play=False)
  cfg.scene.num_envs = 8
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum = {}

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  actions = torch.randn(8, 15, device="cuda:0") * 0.2
  env.step(actions)

  robot = env.scene["robot"]
  foot_ids, _ = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True)
  torso_ids, _ = robot.find_bodies(("torso_link",), preserve_order=True)
  site_ids, _ = robot.find_sites(("left_foot_center", "right_foot_center"), preserve_order=True)
  jnt_ids = list(range(15))

  assert torch.allclose(get_root_pos_w(env, robot), robot.data.root_link_pos_w, atol=1e-6)
  assert torch.allclose(get_root_quat_w(env, robot), robot.data.root_link_quat_w, atol=1e-6)
  assert torch.allclose(get_projected_gravity_b(env, robot), robot.data.projected_gravity_b, atol=1e-6)
  assert torch.allclose(get_root_lin_vel_b(env, robot), robot.data.root_link_lin_vel_b, atol=1e-6)
  assert torch.allclose(get_root_ang_vel_b(env, robot), robot.data.root_link_ang_vel_b, atol=1e-6)
  assert torch.allclose(get_body_pos_w(env, robot, foot_ids), robot.data.body_link_pos_w[:, foot_ids], atol=1e-6)
  assert torch.allclose(get_body_lin_vel_w(env, robot, foot_ids), robot.data.body_link_lin_vel_w[:, foot_ids], atol=1e-6)
  assert torch.allclose(get_single_body_quat_w(env, robot, torso_ids[0]), robot.data.body_link_quat_w[:, torso_ids[0]], atol=1e-6)
  assert torch.allclose(get_single_body_ang_vel_w(env, robot, torso_ids[0]), robot.data.body_link_ang_vel_w[:, torso_ids[0]], atol=1e-6)
  assert torch.allclose(get_site_pos_w(env, robot, site_ids), robot.data.site_pos_w[:, site_ids], atol=1e-6)
  assert torch.allclose(
    get_soft_joint_pos_limits(env, robot, jnt_ids),
    robot.data.soft_joint_pos_limits[:, jnt_ids],
    atol=1e-6,
  )

  # Stepping must invalidate the cache automatically via sim data listener.
  before_lin_vel = get_root_lin_vel_b(env, robot).clone()
  env.step(actions)
  after_lin_vel = get_root_lin_vel_b(env, robot)
  assert torch.allclose(after_lin_vel, robot.data.root_link_lin_vel_b, atol=1e-6)
  assert not torch.allclose(before_lin_vel, after_lin_vel)

  # Verify contiguous G1LowerBodyPdAction fast path matches explicit indexed formula.
  pd_term = env.action_manager.get_term("lower_body_pos")
  assert getattr(pd_term, "_all_joints_contiguous", False) is True
  q = robot.data.joint_pos[:, pd_term.all_joint_ids]
  qd = robot.data.joint_vel[:, pd_term.all_joint_ids]
  expected_torques = (pd_term.kp * (pd_term._target_pos_all - q) - pd_term.kd * qd).clamp(
    -pd_term.effort_limits, pd_term.effort_limits
  )
  pd_term.apply_actions()
  assert torch.allclose(pd_term.torques, expected_torques, atol=1e-6)
  env.close()
