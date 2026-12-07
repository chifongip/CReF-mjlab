"""Unit tests for the standalone CReFSim2SimPolicy (no DDS or holosoma required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ort = pytest.importorskip("onnxruntime")

from cref_mjlab.sim2sim.policy import (  # noqa: E402
  KEY_MAP,
  ControlMode,
  CReFSim2SimConfig,
  CReFSim2SimPolicy,
  PolicyCommand,
  pack_cmd_vel,
  quat_rotate_inverse,
  unpack_cmd_vel,
)


def _export_dummy_cref_onnx(path: Path) -> Path:
  """Export a deterministic CReFActorModel to ONNX (requires torch + rsl_rl in root env)."""
  torch = pytest.importorskip("torch")
  pytest.importorskip("rsl_rl")
  from tensordict import TensorDict

  from cref_mjlab.rl.actor import CReFActorModel

  torch.manual_seed(0)
  obs = TensorDict(
    {
      "proprio": torch.zeros(1, 54, dtype=torch.float32),
      "depth": torch.zeros(1, 1, 48, 64, dtype=torch.float32),
    },
    batch_size=[1],
  )
  actor = CReFActorModel(
    obs=obs,
    obs_groups={"actor": ["proprio", "depth"]},
    obs_set="actor",
    output_dim=15,
    obs_normalization=True,
    ablation="full",
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
  )
  actor.eval()
  onnx_model = actor.as_onnx()
  onnx_model.eval()
  torch.onnx.export(
    onnx_model,
    onnx_model.get_dummy_inputs(),
    str(path),
    export_params=True,
    opset_version=18,
    input_names=onnx_model.input_names,
    output_names=onnx_model.output_names,
    dynamo=False,
  )
  return path


def _make_offline_policy(onnx_path: Path) -> CReFSim2SimPolicy:
  return CReFSim2SimPolicy(
    CReFSim2SimConfig(model_path=onnx_path),
    connect_dds=False,
    connect_depth=False,
  )


def _keys_mask(*buttons: str) -> int:
  return sum(1 << KEY_MAP[btn] for btn in buttons)


def test_cmd_vel_reserve_roundtrip() -> None:
  assert unpack_cmd_vel([0, 0, 0, 0]) == (0.0, 0.0, 0.0)
  packed = pack_cmd_vel(0.75, 0.0, -0.35)
  vx, vy, vyaw = unpack_cmd_vel(packed)
  assert (vx, vy, vyaw) == pytest.approx((0.75, 0.0, -0.35))


def test_quat_rotate_inverse_identity_and_pitch() -> None:
  g_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)
  np.testing.assert_allclose(quat_rotate_inverse(np.array([1, 0, 0, 0]), g_world), g_world, atol=1e-6)

  # +90 deg pitch around +Y: world -Z aligns with body +X.
  q_pitch_90 = np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0], dtype=np.float32)
  np.testing.assert_allclose(
    quat_rotate_inverse(q_pitch_90, g_world), np.array([1.0, 0.0, 0.0]), atol=1e-6
  )


def test_proprio_layout_and_15_to_29_action_mapping(tmp_path: Path) -> None:
  onnx_path = _export_dummy_cref_onnx(tmp_path / "cref_test.onnx")
  policy = _make_offline_policy(onnx_path)
  policy.stand_mode = False
  policy.lin_vel_x = 0.6
  policy.ang_vel_z = -0.2

  quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
  ang_vel = np.array([0.4, -0.8, 1.2], dtype=np.float32)
  q_all = policy.q0_all + 0.05
  dq_all = np.full(29, 2.0, dtype=np.float32)

  proprio = policy.build_proprio(quat, ang_vel, q_all, dq_all)
  assert proprio.shape == (1, 54) and proprio.dtype == np.float32
  np.testing.assert_allclose(proprio[0, 0:3], ang_vel * 0.25, atol=1e-6)
  np.testing.assert_allclose(proprio[0, 3:6], [0.0, 0.0, -1.0], atol=1e-6)
  np.testing.assert_allclose(proprio[0, 6:9], [0.6, 0.0, -0.2], atol=1e-6)
  np.testing.assert_allclose(proprio[0, 9:24], np.full(15, 0.05), atol=1e-6)
  np.testing.assert_allclose(proprio[0, 24:39], np.full(15, 0.1), atol=1e-6)
  np.testing.assert_allclose(proprio[0, 39:54], np.zeros(15), atol=1e-6)

  depth = np.full((1, 1, 48, 64), 0.25, dtype=np.float32)
  q_target = policy.infer_target_q(quat, ang_vel, q_all, dq_all, depth)
  assert q_target.shape == (29,)
  assert np.isfinite(q_target).all()
  # Upper 14 arm joints are held at q0_upper = 0.0 (not overwritten by lower-body actions).
  np.testing.assert_allclose(q_target[15:], policy.q0_all[15:], atol=1e-6)
  # Lower 15 joints equal q0_lower + 0.25 * last_lower_action.
  np.testing.assert_allclose(
    q_target[:15], policy.q0_all[:15] + 0.25 * policy.last_lower_action, atol=1e-6
  )
  # Recurrent hidden states updated from zero.
  assert np.abs(policy._h_gru).sum() > 0.0
  assert np.abs(policy._h_est).sum() > 0.0

  # Stopping resets hidden states and last_lower_action.
  policy.dispatch_command(PolicyCommand.STOP)
  assert policy.mode is ControlMode.HOLD
  np.testing.assert_array_equal(policy._h_gru, 0.0)
  np.testing.assert_array_equal(policy._h_est, 0.0)
  np.testing.assert_array_equal(policy._c_est, 0.0)
  np.testing.assert_array_equal(policy.last_lower_action, 0.0)


def test_joystick_combos_and_velocity_clamping(tmp_path: Path) -> None:
  onnx_path = _export_dummy_cref_onnx(tmp_path / "cref_joy.onnx")
  policy = _make_offline_policy(onnx_path)

  # A+X triggers INIT once on rising edge.
  assert policy.handle_joystick(_keys_mask("A", "X"), 0.0, 0.0) == [PolicyCommand.INIT]
  assert policy.mode is ControlMode.INIT
  assert policy.handle_joystick(_keys_mask("A", "X"), 0.0, 0.0) == []

  # Start enters POLICY, R2 switches to WALK.
  assert policy.handle_joystick(_keys_mask("start"), 0.0, 0.0) == [PolicyCommand.START]
  assert policy.mode is ControlMode.POLICY
  assert policy.stand_mode is True
  assert policy.handle_joystick(_keys_mask("R2"), 0.0, 0.0) == [PolicyCommand.STAND_TOGGLE]
  assert policy.stand_mode is False

  # Forward stick clamped to [0.0, max_vx], negative ly clamped to 0.0, right stick maps to -wz.
  policy.handle_joystick(0, 0.8, 0.5)
  assert policy.lin_vel_x == pytest.approx(0.8)
  assert policy.ang_vel_z == pytest.approx(-0.25)

  policy.handle_joystick(0, -0.7, -0.4)
  assert policy.lin_vel_x == pytest.approx(0.0)
  assert policy.ang_vel_z == pytest.approx(0.2)

  # Fixed forward speed override (A+up x3 + L1+R1).
  for _ in range(3):
    policy.handle_joystick(_keys_mask("A", "up"), 0.0, 0.0)
    policy.handle_joystick(0, 0.0, 0.0)
  policy.handle_joystick(_keys_mask("L1", "R1"), 0.0, 0.0)
  assert policy.fixed_x_enabled is True
  assert policy.lin_vel_x == pytest.approx(0.3)

  # L2 zeros velocity and clears fixed-x override.
  policy.handle_joystick(_keys_mask("L2"), 0.0, 0.0)
  assert policy.fixed_x_enabled is False
  assert policy.lin_vel_x == pytest.approx(0.0)


def test_keyboard_controls(tmp_path: Path) -> None:
  onnx_path = _export_dummy_cref_onnx(tmp_path / "cref_kbd.onnx")
  policy = _make_offline_policy(onnx_path)

  policy.handle_key("i")
  assert policy.mode is ControlMode.INIT
  policy.handle_key("]")
  assert policy.mode is ControlMode.POLICY
  policy.handle_key("=")
  assert policy.stand_mode is False
  policy.handle_key("w")
  policy.handle_key("w")
  policy.handle_key("q")
  assert policy.lin_vel_x == pytest.approx(0.2)
  assert policy.ang_vel_z == pytest.approx(0.1)
  policy.handle_key("z")
  assert policy.lin_vel_x == pytest.approx(0.0) and policy.ang_vel_z == pytest.approx(0.0)
  policy.handle_key("o")
  assert policy.mode is ControlMode.HOLD
