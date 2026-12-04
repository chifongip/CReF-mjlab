"""Tests for mjlab playback (uv run play) and playback checkpoints across CReF tasks."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scripts import play as play_mod
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import get_checkpoint_path
from mjlab.viewer import ViewerConfig
from tensordict import TensorDict

import cref_mjlab.tasks  # noqa: F401
from cref_mjlab.mdp.commands import CReFTerrainVelocityCommandCfg, CReFVelocityCommandCfg
from cref_mjlab.mdp.events import reset_root_state_tile_axis
from cref_mjlab.rl import CReFActorModel, CReFOnPolicyRunner
from cref_mjlab.rl.eval_utils import make_eval_env_and_actor

ALL_CREF_TASKS = (
  "CReF-G1-Full",
  "CReF-G1-NoCrossAttn",
  "CReF-G1-NoGRF",
  "CReF-G1-NoHighwayGate",
  "CReF-G1-FCQR",
  "CReF-G1-Flat",
)


def test_play_env_and_viewer_cfg_defaults() -> None:
  for task_id in ALL_CREF_TASKS:
    train_cfg = load_env_cfg(task_id, play=False)
    assert train_cfg.scene.num_envs == 4096
    assert "randomize_terrain" not in train_cfg.events

    play_cfg = load_env_cfg(task_id, play=True)
    assert play_cfg.scene.num_envs == 1
    assert play_cfg.viewer.origin_type == ViewerConfig.OriginType.ASSET_BODY
    assert play_cfg.viewer.entity_name == "robot"
    assert play_cfg.viewer.body_name == "torso_link"
    assert play_cfg.viewer.reward_bar_max_terms >= len(play_cfg.rewards)

    event_keys = list(play_cfg.events.keys())
    assert "reset_base" in event_keys
    if task_id == "CReF-G1-Flat":
      assert train_cfg.scene.terrain is not None
      assert train_cfg.scene.terrain.terrain_type == "plane"
      assert train_cfg.scene.terrain.terrain_generator is None
      assert train_cfg.curriculum == {}
      assert "out_of_terrain_bounds" not in train_cfg.terminations
      assert "randomize_terrain" not in event_keys
    else:
      assert "randomize_terrain" in event_keys
      assert event_keys.index("randomize_terrain") < event_keys.index("reset_base")

    cmd_cfg = train_cfg.commands["twist"]
    if task_id == "CReF-G1-Flat":
      # Flat diagnostic keeps the omni-heading 0-1 m/s command and uniform spawn.
      assert type(cmd_cfg) is CReFVelocityCommandCfg
      assert cmd_cfg.ranges.lin_vel_x == (0.0, 1.0)
      assert train_cfg.events["reset_base"].func is envs_mdp.reset_root_state_uniform
    else:
      assert isinstance(cmd_cfg, CReFTerrainVelocityCommandCfg)
      assert cmd_cfg.ranges.lin_vel_x == (0.4, 1.0)
      assert cmd_cfg.rel_standing_envs == pytest.approx(0.1)
      assert train_cfg.events["reset_base"].func is reset_root_state_tile_axis
      assert play_cfg.events["reset_base"].func is reset_root_state_tile_axis
    assert cmd_cfg.ranges.lin_vel_y == (0.0, 0.0)


def test_cref_velocity_command_forward_only_and_viser_gui_safe() -> None:
  from cref_mjlab.mdp.commands import CReFVelocityCommand, make_cref_command_cfg

  cfg = make_cref_command_cfg()
  mock_env = SimpleNamespace(
    num_envs=64,
    device="cpu",
    step_dt=0.02,
    scene={"robot": SimpleNamespace(data=SimpleNamespace(heading_w=torch.zeros(64)))},
  )
  term = cfg.build(mock_env)  # type: ignore[arg-type]
  assert isinstance(term, CReFVelocityCommand)

  term._resample_command(torch.arange(64))
  term._resolve_command(torch.zeros(64))
  assert torch.all(term.command[:, 0] >= 0.0)
  assert torch.all(term.command[:, 0] <= 1.0)
  assert torch.all(term.command[:, 1] == 0.0)

  # Mirror viser.GuiApi.add_slider's exact bounds checks so zero-width lin_vel_y cannot crash play.
  class _StubSlider:
    def __init__(self, label, *, min, max, step, initial_value, disabled=False):
      if max < min:
        raise ValueError(f"max ({max}) < min ({min})")
      if step <= 0:
        raise ValueError(f"step ({step}) <= 0")
      if not (max >= initial_value >= min):
        raise ValueError(f"initial_value ({initial_value}) outside [{min}, {max}]")
      self.label = label
      self.min = min
      self.max = max
      self.step = step
      self.value = initial_value
      self.disabled = disabled

    def on_update(self, fn):
      return fn

  class _StubControl:
    def __init__(self, initial_value=False):
      self.value = initial_value

    def on_click(self, fn):
      return fn

  sliders: list[_StubSlider] = []

  class _StubGui:
    def add_folder(self, _name):
      return nullcontext()

    def add_checkbox(self, _label, initial_value=False):
      return _StubControl(initial_value)

    def add_slider(self, label, *, min, max, step, initial_value, disabled=False):
      s = _StubSlider(
        label, min=min, max=max, step=step, initial_value=initial_value, disabled=disabled
      )
      sliders.append(s)
      return s

    def add_button(self, _label, icon=None):
      del icon
      return _StubControl()

  term.create_gui("twist", SimpleNamespace(gui=_StubGui()), lambda: 0)  # type: ignore[arg-type]
  assert len(term._joystick_sliders) == 3
  sx, sy, sz = term._joystick_sliders
  assert sx.min == 0.0 and sx.max == 1.0 and not sx.disabled
  assert sy.min == 0.0 and sy.max == 0.0 and sy.value == 0.0 and sy.disabled
  assert sz.min == -0.5 and sz.max == 0.5 and not sz.disabled


def test_latest_checkpoint_isolated_per_task_variant(tmp_path: Path) -> None:
  exp_root = tmp_path / "cref_g1"
  expected_suffixes = {
    "CReF-G1-Full": "full",
    "CReF-G1-NoCrossAttn": "no_cross_attn",
    "CReF-G1-NoGRF": "no_grf",
    "CReF-G1-NoHighwayGate": "no_highway_gate",
    "CReF-G1-FCQR": "fcqr",
    "CReF-G1-Flat": "flat",
  }

  for idx, suffix in enumerate(expected_suffixes.values(), start=1):
    run_dir = exp_root / f"2026-01-0{idx}_00-00-00_{suffix}"
    run_dir.mkdir(parents=True)
    (run_dir / "model_2.pt").write_bytes(b"ckpt2")
    (run_dir / "model_10.pt").write_bytes(b"ckpt10")

  for task_id, suffix in expected_suffixes.items():
    rl_cfg = load_rl_cfg(task_id)
    assert rl_cfg.experiment_name == "cref_g1"
    ckpt = get_checkpoint_path(exp_root, rl_cfg.load_run, rl_cfg.load_checkpoint)
    assert ckpt.parent.name.endswith(f"_{suffix}")
    assert ckpt.name == "model_10.pt"


def test_actor_load_state_dict_invalidates_rollout_cache_and_reset_shapes() -> None:
  obs = TensorDict(
    {
      "proprio": torch.randn(3, 54),
      "depth": torch.randn(3, 1, 48, 64),
    },
    batch_size=[3],
  )
  actor = CReFActorModel(
    obs=obs,
    obs_groups={"actor": ["proprio", "depth"]},
    obs_set="actor",
    output_dim=15,
  )
  actor.eval()

  with torch.no_grad():
    out_before = actor(obs).clone()
  assert actor._rollout_depth is not None
  assert actor.get_hidden_state() is not None

  # Perturb depth tokenizer weights and reload via load_state_dict; cache must invalidate.
  modified_sd = {k: v.clone() for k, v in actor.state_dict().items()}
  modified_sd["depth_tokenizer.conv.0.weight"] += 0.5
  actor.load_state_dict(modified_sd)
  assert actor._rollout_depth is None

  # Reset hidden states so comparison isolates the weight update on the identical depth input.
  actor.reset()
  with torch.no_grad():
    out_after = actor(obs)
  assert not torch.allclose(out_before, out_after)

  # Reset with 1D bool, 1D float, and 2D (B, 1) masks.
  for dones in (
    torch.tensor([True, False, True]),
    torch.tensor([1.0, 0.0, 1.0]),
    torch.tensor([[1], [0], [1]], dtype=torch.int64),
  ):
    with torch.no_grad():
      actor(obs)
    actor.reset(dones=dones)
    h_gru, h_est, c_est = actor.get_hidden_state()  # type: ignore[misc]
    assert torch.all(h_gru[:, 0, :] == 0.0)
    assert torch.all(h_gru[:, 2, :] == 0.0)
    assert torch.any(h_gru[:, 1, :] != 0.0)
    assert torch.all(h_est[:, 0, :] == 0.0)
    assert torch.all(c_est[:, 0, :] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for playback smoke test")
def test_runner_playback_checkpoint_and_mjlab_run_play(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  task_id = "CReF-G1-Full"
  log_root = tmp_path / "logs"
  run_dir = log_root / "cref_g1" / "2026-01-01_00-00-00_full"
  # Also create a newer unrelated ablation run to verify `latest` ignores it.
  other_dir = log_root / "cref_g1" / "2026-01-02_00-00-00_no_cross_attn"
  other_dir.mkdir(parents=True)
  (other_dir / "model_999.pt").write_bytes(b"not a full checkpoint")

  env_cfg = load_env_cfg(task_id, play=False)
  env_cfg.scene.num_envs = 8
  env_cfg.scene.terrain.terrain_type = "plane"
  env_cfg.scene.terrain.terrain_generator = None
  env_cfg.terminations.pop("out_of_terrain_bounds", None)
  env_cfg.curriculum = {}

  rl_cfg = load_rl_cfg(task_id)
  rl_cfg.num_steps_per_env = 8
  rl_cfg.max_iterations = 3
  rl_cfg.save_interval = 2
  rl_cfg.logger = "tensorboard"

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
  vec_env = RslRlVecEnvWrapper(raw_env)

  runner_cls = load_runner_cls(task_id) or CReFOnPolicyRunner
  runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=str(run_dir), device="cuda:0")
  runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)

  ckpt_0 = run_dir / "model_0.pt"
  ckpt_2 = run_dir / "model_2.pt"
  assert ckpt_0.exists() and ckpt_2.exists()

  playback_ckpt = run_dir / "playback_only.pt"
  runner.save_playback_checkpoint(str(playback_ckpt))
  assert playback_ckpt.exists()
  assert playback_ckpt.stat().st_size < ckpt_2.stat().st_size
  playback_payload = torch.load(playback_ckpt, map_location="cpu", weights_only=False)
  assert "actor_state_dict" in playback_payload
  assert "critic_state_dict" not in playback_payload
  assert "optimizer_state_dict" not in playback_payload

  bare_actor_ckpt = run_dir / "bare_actor.pt"
  torch.save({"actor_state_dict": playback_payload["actor_state_dict"]}, bare_actor_ckpt)

  # 1. Verify full resume restores common_step_counter and resets actor state.
  saved_step_counter = vec_env.unwrapped.common_step_counter
  assert saved_step_counter > 0
  vec_env.unwrapped.common_step_counter = 0
  runner.load(str(ckpt_2), map_location="cuda:0")
  assert vec_env.unwrapped.common_step_counter == saved_step_counter
  assert runner.alg.actor.get_hidden_state() is None
  assert runner.alg.actor._rollout_depth is None

  # 2. Verify playback-only load preserves common_step_counter and resets hidden state/cache.
  with torch.no_grad():
    runner.alg.actor(vec_env.get_observations())
  assert runner.alg.actor.get_hidden_state() is not None
  assert runner.alg.actor._rollout_depth is not None

  vec_env.unwrapped.common_step_counter = 0
  runner.load(str(ckpt_2), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  assert vec_env.unwrapped.common_step_counter == 0
  assert runner.alg.actor.get_hidden_state() is None
  assert runner.alg.actor._rollout_depth is None

  # 3. Verify actor-only checkpoints load with both load_cfg={"actor": True} and load_cfg=None.
  for ckpt in (playback_ckpt, bare_actor_ckpt):
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    runner.load(str(ckpt), load_cfg=None, strict=True, map_location="cuda:0")
    assert runner.alg.actor.get_hidden_state() is None

  vec_env.close()

  # 4. End-to-end mjlab.scripts.play.run_play with CheckpointManager hot-swap & `latest`.
  observed: dict[str, object] = {}

  class _StubViserViewer:
    def __init__(self, env, policy, checkpoint_manager=None, **_kwargs):
      self.env = env
      self.policy = policy
      self.ckpt_mgr = checkpoint_manager

    def run(self) -> None:
      observed["num_envs"] = self.env.num_envs
      observed["step_counter_before"] = self.env.unwrapped.common_step_counter
      for _ in range(5):
        with torch.no_grad():
          obs = self.env.get_observations()
          actions = self.policy(obs)
          _, _, dones, _ = self.env.step(actions)
          self.policy.reset(dones)
      if self.ckpt_mgr is not None:
        entries = self.ckpt_mgr.fetch_available()
        observed["available"] = [name for name, _ in entries]
        observed["initial_ckpt"] = self.ckpt_mgr.current_name
        if "model_0.pt" in observed["available"] and self.ckpt_mgr.current_name != "model_0.pt":
          self.policy = self.ckpt_mgr.load_checkpoint("model_0.pt")
          self.env.reset()
          self.policy.reset()
          for _ in range(4):
            with torch.no_grad():
              obs = self.env.get_observations()
              actions = self.policy(obs)
              _, _, dones, _ = self.env.step(actions)
              self.policy.reset(dones)

  monkeypatch.setattr(play_mod, "ViserPlayViewer", _StubViserViewer)

  play_mod.run_play(
    task_id,
    play_mod.PlayConfig(
      checkpoint_file="latest",
      log_root=str(log_root),
      viewer="viser",
      device="cuda:0",
    ),
  )
  assert observed["num_envs"] == 1
  assert observed["step_counter_before"] == 0
  assert observed["initial_ckpt"] == "model_2.pt"
  assert "model_0.pt" in observed["available"]  # type: ignore[operator]
  assert "model_2.pt" in observed["available"]  # type: ignore[operator]

  # 5. End-to-end run_play with actor-only playback checkpoint + offscreen MP4 recording.
  play_mod.run_play(
    task_id,
    play_mod.PlayConfig(
      checkpoint_file=str(playback_ckpt),
      viewer="viser",
      video=True,
      video_length=4,
      video_height=64,
      video_width=64,
      device="cuda:0",
    ),
  )
  videos = list((run_dir / "videos" / "play").glob("*.mp4"))
  assert len(videos) >= 1 and videos[0].stat().st_size > 0

  # 6. Verify eval_utils loads both actor-only checkpoints and `latest` with deterministic terrain.
  for ckpt_arg in (playback_ckpt, "latest"):
    eval_env, eval_actor = make_eval_env_and_actor(
      task_id=task_id,
      checkpoint=ckpt_arg,
      device="cuda:0",
      num_envs=2,
      episode_length_s=2.0,
      forward_vx=0.5,
      log_root=log_root,
    )
    assert "randomize_terrain" not in eval_env.unwrapped.cfg.events
    obs, _ = eval_env.reset()
    with torch.no_grad():
      act = eval_actor(obs, stochastic_output=False)
    assert act.shape == (2, 15)
    eval_env.close()
