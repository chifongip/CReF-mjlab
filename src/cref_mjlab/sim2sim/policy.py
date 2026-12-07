"""Standalone 50 Hz CReF sim2sim policy runner (unitree_sdk2py + onnxruntime + mmap)."""

from __future__ import annotations

import json
import logging
import select
import struct
import sys
import termios
import tty
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort

from cref_mjlab.assets import ASSET_ROOT
from cref_mjlab.sim2sim.depth_sensor import SimDepthShmSensor
from cref_mjlab.sim2sim.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Wireless-controller bit order matching cref_mjlab.sim2sim.bridge.KEY_MAP.
KEY_MAP: dict[str, int] = {
  "R1": 0,
  "L1": 1,
  "start": 2,
  "select": 3,
  "R2": 4,
  "L2": 5,
  "F1": 6,
  "F2": 7,
  "A": 8,
  "B": 9,
  "X": 10,
  "Y": 11,
  "up": 12,
  "right": 13,
  "down": 14,
  "left": 15,
}


class ControlMode(Enum):
  """High-level policy execution state."""

  HOLD = auto()
  INIT = auto()
  POLICY = auto()


class PolicyCommand(Enum):
  """Discrete state & parameter commands from Xbox controller or keyboard."""

  INIT = auto()
  START = auto()
  STOP = auto()
  STAND_TOGGLE = auto()
  ZERO_VELOCITY = auto()
  KP_UP = auto()
  KP_DOWN = auto()
  KP_UP_FINE = auto()
  KP_DOWN_FINE = auto()
  KP_RESET = auto()
  FIXED_X_UP = auto()
  FIXED_X_DOWN = auto()
  FIXED_X_TOGGLE = auto()


# Xbox wireless-controller bindings reusing the RPL-mjlab / FALCON general locomotion layout.
JOYSTICK_COMMANDS: dict[tuple[str, ...], PolicyCommand] = {
  ("A", "X"): PolicyCommand.INIT,
  ("start",): PolicyCommand.START,
  ("B", "Y"): PolicyCommand.STOP,
  ("R2",): PolicyCommand.STAND_TOGGLE,
  ("L2",): PolicyCommand.ZERO_VELOCITY,
  ("Y", "left"): PolicyCommand.KP_DOWN,
  ("Y", "right"): PolicyCommand.KP_UP,
  ("A", "left"): PolicyCommand.KP_DOWN_FINE,
  ("A", "right"): PolicyCommand.KP_UP_FINE,
  ("A", "Y"): PolicyCommand.KP_RESET,
  ("A", "B"): PolicyCommand.KP_RESET,
  ("A", "up"): PolicyCommand.FIXED_X_UP,
  ("A", "down"): PolicyCommand.FIXED_X_DOWN,
  ("L1", "R1"): PolicyCommand.FIXED_X_TOGGLE,
}

JOYSTICK_GUIDE = """\
CReF Xbox controls (sim2sim: pad plugged into the run_sim host):
  A+X              - init pose (ramp to stand pose & reset RNN)
  start            - start CReF policy
  B+Y              - stop policy (hold current pose)
  R2               - toggle stand / walk
  L2               - zero velocity
  left stick       - forward speed [0.0, max_vx] m/s (lateral zeroed)
  right stick      - yaw rate [-max_wz, +max_wz] rad/s
  Y+left / Y+right - kp scale -/+ 0.10
  A+left / A+right - kp scale -/+ 0.01
  A+Y (or A+B)     - reset kp scale to 1.0
  A+up / A+down    - fixed forward speed +/- 0.1 m/s
  L1+R1            - toggle fixed forward speed
MuJoCo window: 7/8 raise/lower elastic band, 9 releases it, R toggles video."""

KEYBOARD_GUIDE = """\
CReF keyboard controls (policy terminal):
  i       - init pose (ramp to stand pose & reset RNN)
  ]       - start CReF policy
  o       - stop policy (hold current pose)
  =       - toggle stand / walk
  w / s   - forward speed +/- 0.1 m/s
  q / e   - yaw rate +/- 0.1 rad/s
  z       - zero velocity
  Ctrl-C  - exit
MuJoCo window: 7/8 raise/lower elastic band, 9 releases it, R toggles video."""


_CMD_VEL_MAGIC = 0x43524546  # "CREF" tag in LowCmd_.reserve[3]


def pack_cmd_vel(vx: float, vy: float, vyaw: float) -> tuple[int, int, int, int]:
  """Pack ``(v_x, v_y, v_yaw)`` floats into ``LowCmd_.reserve`` (4 x uint32)."""
  words = struct.unpack("<3I", struct.pack("<3f", float(vx), float(vy), float(vyaw)))
  return (words[0], words[1], words[2], _CMD_VEL_MAGIC)


def unpack_cmd_vel(reserve) -> tuple[float, float, float]:
  """Unpack ``(v_x, v_y, v_yaw)`` from ``LowCmd_.reserve``; returns zeros if untagged."""
  if reserve is None or len(reserve) < 4 or int(reserve[3]) != _CMD_VEL_MAGIC:
    return (0.0, 0.0, 0.0)
  return struct.unpack(
    "<3f", struct.pack("<3I", int(reserve[0]), int(reserve[1]), int(reserve[2]))
  )


def quat_rotate_inverse(quat_wxyz: np.ndarray, vec: np.ndarray) -> np.ndarray:
  """Rotate 3D vector ``vec`` from world frame into body frame defined by ``quat_wxyz``."""
  w = float(quat_wxyz[0])
  q_vec = np.asarray(quat_wxyz[1:4], dtype=np.float32)
  v = np.asarray(vec, dtype=np.float32)
  a = v * (2.0 * w * w - 1.0)
  b = 2.0 * w * np.cross(q_vec, v)
  c = 2.0 * float(np.dot(q_vec, v)) * q_vec
  return (a - b + c).astype(np.float32, copy=False)


def _load_g1_model() -> dict:
  return json.loads((ASSET_ROOT / "robots" / "g1" / "g1_model.json").read_text())


@dataclass
class CReFSim2SimConfig:
  """Runtime configuration for ``CReFSim2SimPolicy``."""

  model_path: Path
  input_mode: str = "joystick"  # "joystick" or "keyboard"
  domain_id: int = 0
  interface: str = "lo"
  shm_name: str = "depth_img_shm"
  depth_required: bool = True
  rl_rate: float = 50.0
  init_steps: int = 250
  max_vx: float = 1.0
  max_wz: float = 0.5
  stick_deadzone: float = 0.05


class TerminalKeyboardReader:
  """Non-blocking single-character reader for Linux TTYs."""

  def __init__(self) -> None:
    self._fd: int | None = None
    self._old_settings = None

  def start(self) -> bool:
    if not sys.stdin.isatty():
      logger.warning("[Keyboard] stdin is not a TTY; keyboard input disabled.")
      return False
    self._fd = sys.stdin.fileno()
    self._old_settings = termios.tcgetattr(self._fd)
    tty.setcbreak(self._fd)
    return True

  def poll_keys(self) -> list[str]:
    if self._fd is None:
      return []
    keys: list[str] = []
    while select.select([sys.stdin], [], [], 0.0)[0]:
      ch = sys.stdin.read(1)
      if not ch:
        break
      keys.append(ch)
    return keys

  def stop(self) -> None:
    if self._fd is not None and self._old_settings is not None:
      termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
      self._fd = None
      self._old_settings = None


class CReFSim2SimPolicy:
  """Standalone 50 Hz CReF recurrent ONNX policy communicating over Unitree SDK2 DDS."""

  def __init__(
    self,
    config: CReFSim2SimConfig,
    *,
    connect_dds: bool = True,
    connect_depth: bool = True,
  ) -> None:
    self.config = config
    g1 = _load_g1_model()

    self.num_motors = len(g1["joint_names"])
    self.num_lower = len(g1["lower_body_joint_names"])
    self.num_upper = len(g1["upper_body_joint_names"])
    if self.num_motors != 29 or self.num_lower != 15 or self.num_upper != 14:
      raise ValueError(
        f"Expected 29 total (15 lower + 14 upper) G1 joints, got "
        f"{self.num_motors} ({self.num_lower} + {self.num_upper})"
      )

    self.q0_all = np.asarray(g1["standing_joint_position_rad"], dtype=np.float32)
    self.kp_base = np.asarray(g1["kp"], dtype=np.float32)
    self.kd_base = np.asarray(g1["kd"], dtype=np.float32)
    self.action_scale = np.asarray(g1["action_scale"][: self.num_lower], dtype=np.float32)
    self.action_clip = float(g1["action_clip"])
    self.kp_level: float = 1.0

    # Policy state machine & commands.
    self.mode = ControlMode.HOLD
    self.stand_mode = True
    self.init_step = 0
    self.init_start_q = self.q0_all.copy()
    self.lin_vel_x = 0.0
    self.ang_vel_z = 0.0
    self.fixed_x_speed = 0.0
    self.fixed_x_enabled = False
    self.last_lower_action = np.zeros(self.num_lower, dtype=np.float32)

    # Latest robot state from rt/lowstate.
    self._state_lock = Lock()
    self._has_low_state = False
    self._base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    self._base_ang_vel = np.zeros(3, dtype=np.float32)
    self._q_measured = self.q0_all.copy()
    self._dq_measured = np.zeros(self.num_motors, dtype=np.float32)

    # Latest wireless controller packet from rt/wirelesscontroller.
    self._joy_lock = Lock()
    self._joy_keys = 0
    self._joy_ly = 0.0
    self._joy_rx = 0.0
    self._prev_combos: set[tuple[str, ...]] = set()

    # Load ONNX model and initialize recurrent states.
    self._init_onnx(config.model_path)

    # Shared-memory depth reader.
    self.depth_sensor: SimDepthShmSensor | None = None
    if connect_depth:
      self.depth_sensor = SimDepthShmSensor(
        shape=(1, 1, 48, 64),
        name=config.shm_name,
        required=config.depth_required,
      )
      self.depth_sensor.start()

    # DDS transport (optional for offline unit tests).
    self._low_cmd = None
    self._low_cmd_pub = None
    self._low_state_sub = None
    self._joy_sub = None
    if connect_dds:
      self._init_dds()

    self.rate = RateLimiter(config.rl_rate)
    self._keyboard: TerminalKeyboardReader | None = None

  # --------------------------------------------------------------------- ONNX
  def _init_onnx(self, model_path: Path) -> None:
    self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = {inp.name: inp for inp in self.session.get_inputs()}
    expected_inputs = {"proprio", "depth", "h_gru", "h_est", "c_est"}
    if set(inputs) != expected_inputs:
      raise ValueError(
        f"ONNX model {model_path} inputs {sorted(inputs)} do not match "
        f"CReF contract {sorted(expected_inputs)}"
      )
    self._h_gru_shape = tuple(int(d) for d in inputs["h_gru"].shape)
    self._h_est_shape = tuple(int(d) for d in inputs["h_est"].shape)
    self._c_est_shape = tuple(int(d) for d in inputs["c_est"].shape)
    self.reset_recurrent_state()

  def reset_recurrent_state(self) -> None:
    self._h_gru = np.zeros(self._h_gru_shape, dtype=np.float32)
    self._h_est = np.zeros(self._h_est_shape, dtype=np.float32)
    self._c_est = np.zeros(self._c_est_shape, dtype=np.float32)
    self.last_lower_action.fill(0.0)

  # ---------------------------------------------------------------------- DDS
  def _init_dds(self) -> None:
    from unitree_sdk2py.core.channel import (
      ChannelFactoryInitialize,
      ChannelPublisher,
      ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

    if self.config.interface:
      ChannelFactoryInitialize(self.config.domain_id, self.config.interface)
    else:
      ChannelFactoryInitialize(self.config.domain_id)

    self._low_cmd = unitree_hg_msg_dds__LowCmd_()
    self._low_cmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    self._low_cmd_pub.Init()

    self._low_state_sub = ChannelSubscriber("rt/lowstate", LowState_)
    self._low_state_sub.Init(self._on_low_state, 1)

    self._joy_sub = ChannelSubscriber("rt/wirelesscontroller", WirelessController_)
    self._joy_sub.Init(self._on_wireless_controller, 1)

  def _on_low_state(self, msg) -> None:
    if msg is None:
      return
    with self._state_lock:
      imu = msg.imu_state
      self._base_quat[:] = imu.quaternion[:4]
      self._base_ang_vel[:] = imu.gyroscope[:3]
      for i in range(self.num_motors):
        m = msg.motor_state[i]
        self._q_measured[i] = m.q
        self._dq_measured[i] = m.dq
      self._has_low_state = True

  def _on_wireless_controller(self, msg) -> None:
    if msg is None:
      return
    with self._joy_lock:
      self._joy_keys = int(msg.keys)
      self._joy_ly = float(msg.ly)
      self._joy_rx = float(msg.rx)

  def _snapshot_state(self) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with self._state_lock:
      return (
        self._has_low_state,
        self._base_quat.copy(),
        self._base_ang_vel.copy(),
        self._q_measured.copy(),
        self._dq_measured.copy(),
      )

  # ------------------------------------------------------------------ control
  def _apply_deadzone(self, value: float) -> float:
    return 0.0 if abs(value) < self.config.stick_deadzone else value

  def handle_joystick(self, keys: int, ly: float, rx: float) -> list[PolicyCommand]:
    """Decode wireless-controller bitmask and stick axes, returning triggered commands."""
    fired: list[PolicyCommand] = []
    active_combos: set[tuple[str, ...]] = set()
    for combo, cmd in JOYSTICK_COMMANDS.items():
      if all((keys >> KEY_MAP[btn]) & 1 for btn in combo):
        active_combos.add(combo)
        if combo not in self._prev_combos:
          fired.append(cmd)
          self.dispatch_command(cmd)
    self._prev_combos = active_combos

    if self.fixed_x_enabled:
      self.lin_vel_x = float(np.clip(self.fixed_x_speed, 0.0, self.config.max_vx))
    elif self.stand_mode:
      self.lin_vel_x = 0.0
    else:
      raw_vx = self._apply_deadzone(ly) * self.config.max_vx
      self.lin_vel_x = float(np.clip(raw_vx, 0.0, self.config.max_vx))

    if self.stand_mode:
      self.ang_vel_z = 0.0
    else:
      raw_wz = -self._apply_deadzone(rx) * self.config.max_wz
      self.ang_vel_z = float(np.clip(raw_wz, -self.config.max_wz, self.config.max_wz))

    return fired

  def handle_key(self, ch: str) -> None:
    """Handle a single terminal keyboard character."""
    key = ch.lower()
    if key == "i":
      self.dispatch_command(PolicyCommand.INIT)
    elif key == "]":
      self.dispatch_command(PolicyCommand.START)
    elif key == "o":
      self.dispatch_command(PolicyCommand.STOP)
    elif key == "=":
      self.dispatch_command(PolicyCommand.STAND_TOGGLE)
    elif key == "z":
      self.dispatch_command(PolicyCommand.ZERO_VELOCITY)
    elif key == "w":
      self.lin_vel_x = float(np.clip(self.lin_vel_x + 0.1, 0.0, self.config.max_vx))
      logger.info(f"cmd vx={self.lin_vel_x:+.2f} m/s, wz={self.ang_vel_z:+.2f} rad/s")
    elif key == "s":
      self.lin_vel_x = float(np.clip(self.lin_vel_x - 0.1, 0.0, self.config.max_vx))
      logger.info(f"cmd vx={self.lin_vel_x:+.2f} m/s, wz={self.ang_vel_z:+.2f} rad/s")
    elif key == "q":
      self.ang_vel_z = float(
        np.clip(self.ang_vel_z + 0.1, -self.config.max_wz, self.config.max_wz)
      )
      logger.info(f"cmd vx={self.lin_vel_x:+.2f} m/s, wz={self.ang_vel_z:+.2f} rad/s")
    elif key == "e":
      self.ang_vel_z = float(
        np.clip(self.ang_vel_z - 0.1, -self.config.max_wz, self.config.max_wz)
      )
      logger.info(f"cmd vx={self.lin_vel_x:+.2f} m/s, wz={self.ang_vel_z:+.2f} rad/s")

  def dispatch_command(self, cmd: PolicyCommand) -> None:
    if cmd is PolicyCommand.INIT:
      with self._state_lock:
        self.init_start_q = self._q_measured.copy()
      self.init_step = 0
      self.mode = ControlMode.INIT
      self.stand_mode = True
      self.lin_vel_x = 0.0
      self.ang_vel_z = 0.0
      self.reset_recurrent_state()
      logger.info("Mode -> INIT (ramping to standing pose, RNN reset)")
    elif cmd is PolicyCommand.START:
      self.mode = ControlMode.POLICY
      logger.info("Mode -> POLICY")
    elif cmd is PolicyCommand.STOP:
      self.mode = ControlMode.HOLD
      self.lin_vel_x = 0.0
      self.ang_vel_z = 0.0
      self.reset_recurrent_state()
      logger.info("Mode -> HOLD (policy stopped, RNN reset)")
    elif cmd is PolicyCommand.STAND_TOGGLE:
      self.stand_mode = not self.stand_mode
      if self.stand_mode:
        self.lin_vel_x = 0.0
        self.ang_vel_z = 0.0
      logger.info(f"Locomotion -> {'STAND' if self.stand_mode else 'WALK'}")
    elif cmd is PolicyCommand.ZERO_VELOCITY:
      self.lin_vel_x = 0.0
      self.ang_vel_z = 0.0
      self.fixed_x_enabled = False
      logger.info("Velocities zeroed")
    elif cmd is PolicyCommand.KP_UP:
      self.kp_level = min(2.0, round(self.kp_level + 0.1, 3))
      logger.info(f"kp_level = {self.kp_level:.2f}")
    elif cmd is PolicyCommand.KP_DOWN:
      self.kp_level = max(0.1, round(self.kp_level - 0.1, 3))
      logger.info(f"kp_level = {self.kp_level:.2f}")
    elif cmd is PolicyCommand.KP_UP_FINE:
      self.kp_level = min(2.0, round(self.kp_level + 0.01, 3))
      logger.info(f"kp_level = {self.kp_level:.2f}")
    elif cmd is PolicyCommand.KP_DOWN_FINE:
      self.kp_level = max(0.1, round(self.kp_level - 0.01, 3))
      logger.info(f"kp_level = {self.kp_level:.2f}")
    elif cmd is PolicyCommand.KP_RESET:
      self.kp_level = 1.0
      logger.info("kp_level reset to 1.00")
    elif cmd is PolicyCommand.FIXED_X_UP:
      self.fixed_x_speed = float(np.clip(round(self.fixed_x_speed + 0.1, 2), 0.0, self.config.max_vx))
      logger.info(
        f"fixed_x_speed = {self.fixed_x_speed:+.2f} m/s ({'on' if self.fixed_x_enabled else 'off'})"
      )
    elif cmd is PolicyCommand.FIXED_X_DOWN:
      self.fixed_x_speed = float(np.clip(round(self.fixed_x_speed - 0.1, 2), 0.0, self.config.max_vx))
      logger.info(
        f"fixed_x_speed = {self.fixed_x_speed:+.2f} m/s ({'on' if self.fixed_x_enabled else 'off'})"
      )
    elif cmd is PolicyCommand.FIXED_X_TOGGLE:
      self.fixed_x_enabled = not self.fixed_x_enabled
      logger.info(
        f"fixed_x_speed = {self.fixed_x_speed:+.2f} m/s ({'on' if self.fixed_x_enabled else 'off'})"
      )

  # -------------------------------------------------------- obs & inference
  def effective_velocity_command(self) -> tuple[float, float, float]:
    """Return active ``(v_x, v_y, v_yaw)`` command fed to the policy."""
    vx = 0.0 if (self.stand_mode and not self.fixed_x_enabled) else self.lin_vel_x
    wz = 0.0 if self.stand_mode else self.ang_vel_z
    return (float(vx), 0.0, float(wz))

  def build_proprio(
    self,
    base_quat: np.ndarray,
    base_ang_vel: np.ndarray,
    q_all: np.ndarray,
    dq_all: np.ndarray,
  ) -> np.ndarray:
    """Build CReF's 54-D proprioceptive vector ``(1, 54)`` float32."""
    ang_vel_scaled = np.asarray(base_ang_vel, dtype=np.float32) * 0.25
    proj_grav = quat_rotate_inverse(base_quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    cmd = np.array(self.effective_velocity_command(), dtype=np.float32)
    q_lower_rel = np.asarray(q_all[: self.num_lower], dtype=np.float32) - self.q0_all[: self.num_lower]
    dq_lower_scaled = np.asarray(dq_all[: self.num_lower], dtype=np.float32) * 0.05
    proprio = np.concatenate(
      (ang_vel_scaled, proj_grav, cmd, q_lower_rel, dq_lower_scaled, self.last_lower_action),
      axis=0,
    ).astype(np.float32, copy=False)
    return proprio[None, :]

  def infer_target_q(
    self,
    base_quat: np.ndarray,
    base_ang_vel: np.ndarray,
    q_all: np.ndarray,
    dq_all: np.ndarray,
    depth: np.ndarray,
  ) -> np.ndarray:
    """Run one recurrent CReF ONNX step and return 29-DoF target joint positions."""
    proprio = self.build_proprio(base_quat, base_ang_vel, q_all, dq_all)
    depth_in = np.asarray(depth, dtype=np.float32).reshape(1, 1, 48, 64)
    actions, h_gru_out, h_est_out, c_est_out = self.session.run(
      ["actions", "h_gru_out", "h_est_out", "c_est_out"],
      {
        "proprio": proprio,
        "depth": depth_in,
        "h_gru": self._h_gru,
        "h_est": self._h_est,
        "c_est": self._c_est,
      },
    )
    self._h_gru = np.asarray(h_gru_out, dtype=np.float32)
    self._h_est = np.asarray(h_est_out, dtype=np.float32)
    self._c_est = np.asarray(c_est_out, dtype=np.float32)

    lower_action = np.clip(actions[0], -self.action_clip, self.action_clip).astype(np.float32)
    self.last_lower_action[:] = lower_action

    # Lower 15 DoFs follow residual policy target; upper 14 arm DoFs hold q0_upper = 0.0.
    q_target = self.q0_all.copy()
    q_target[: self.num_lower] += lower_action * self.action_scale
    return q_target

  def compute_command(
    self,
    base_quat: np.ndarray,
    base_ang_vel: np.ndarray,
    q_all: np.ndarray,
    dq_all: np.ndarray,
    depth: np.ndarray,
  ) -> np.ndarray:
    """Compute 29-DoF target joint positions according to the active ControlMode."""
    if self.mode is ControlMode.INIT:
      alpha = min(1.0, (self.init_step + 1) / max(1, self.config.init_steps))
      self.init_step = min(self.init_step + 1, self.config.init_steps)
      return self.init_start_q + (self.q0_all - self.init_start_q) * alpha
    if self.mode is ControlMode.POLICY:
      return self.infer_target_q(base_quat, base_ang_vel, q_all, dq_all, depth)
    return q_all.copy()

  def _publish_low_cmd(self, q_target: np.ndarray) -> None:
    if self._low_cmd is None or self._low_cmd_pub is None:
      return
    kp = self.kp_base * self.kp_level
    kd = self.kd_base
    for i in range(self.num_motors):
      m = self._low_cmd.motor_cmd[i]
      m.mode = 1
      m.q = float(q_target[i])
      m.dq = 0.0
      m.tau = 0.0
      m.kp = float(kp[i])
      m.kd = float(kd[i])
    self._low_cmd.reserve[:] = pack_cmd_vel(*self.effective_velocity_command())
    self._low_cmd_pub.Write(self._low_cmd)

  # ---------------------------------------------------------------- main loop
  def step(self) -> None:
    if self.config.input_mode == "joystick":
      with self._joy_lock:
        keys, ly, rx = self._joy_keys, self._joy_ly, self._joy_rx
      self.handle_joystick(keys, ly, rx)
    elif self._keyboard is not None:
      for ch in self._keyboard.poll_keys():
        self.handle_key(ch)

    has_state, base_quat, base_ang_vel, q_all, dq_all = self._snapshot_state()
    if not has_state:
      return
    depth = (
      self.depth_sensor.get_latest()
      if self.depth_sensor is not None
      else np.full((1, 1, 48, 64), 0.5, dtype=np.float32)
    )
    q_target = self.compute_command(base_quat, base_ang_vel, q_all, dq_all, depth)
    self._publish_low_cmd(q_target)

  def run(self) -> None:
    guide = JOYSTICK_GUIDE if self.config.input_mode == "joystick" else KEYBOARD_GUIDE
    for line in guide.splitlines():
      logger.info(line)
    if self.config.input_mode == "keyboard":
      self._keyboard = TerminalKeyboardReader()
      self._keyboard.start()
    try:
      while True:
        self.step()
        self.rate.sleep()
    except KeyboardInterrupt:
      logger.info("Policy stopped by user.")
    finally:
      if self._keyboard is not None:
        self._keyboard.stop()
      if self.depth_sensor is not None:
        self.depth_sensor.stop()
