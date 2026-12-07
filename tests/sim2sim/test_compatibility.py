"""Compatibility checks for Unitree CRC and read-only POSIX shared-memory depth reader."""

from __future__ import annotations

import subprocess
import sys
from multiprocessing import shared_memory

import numpy as np
import pytest

from cref_mjlab.sim2sim.depth_sensor import SimDepthShmSensor


def test_g1_low_state_checksum_matches_unitree_sdk() -> None:
  sdk = pytest.importorskip("unitree_sdk2py.idl.default")
  from cref_mjlab.sim2sim.unitree_crc import low_state_crc

  message = sdk.unitree_hg_msg_dds__LowState_()
  message.mode_pr = 1
  message.tick = 20
  message.imu_state.quaternion[0] = 0.99
  message.motor_state[10].tau_est = 1.34
  message.reserve[3] = 134
  message.crc = 37

  assert low_state_crc(message) == 0x6460AB8E


def test_policy_exit_preserves_simulators_depth_buffer() -> None:
  shape = (1, 1, 48, 64)
  frames = np.full(shape, 0.25, dtype=np.float32)
  block = shared_memory.SharedMemory(create=True, size=frames.nbytes)
  block.buf[:] = frames.tobytes()
  reader = """
import sys
from cref_mjlab.sim2sim.depth_sensor import SimDepthShmSensor

sensor = SimDepthShmSensor((1, 1, 48, 64), name=sys.argv[1])
sensor.start()
assert (sensor.get_latest() == 0.25).all()
sensor.stop()
"""
  try:
    for _ in range(2):
      subprocess.run([sys.executable, "-c", reader, block.name], check=True, timeout=10)
  finally:
    block.close()
    block.unlink()


def test_depth_sensor_handles_missing_and_invalid_blocks() -> None:
  shape = (1, 1, 48, 64)
  missing = f"cref_sim2sim_missing_{sys.version_info.major}_{sys.version_info.minor}"
  optional = SimDepthShmSensor(shape, name=missing, required=False)
  optional.start()
  np.testing.assert_array_equal(optional.get_latest(), np.full(shape, 0.5, dtype=np.float32))
  optional.stop()

  with pytest.raises(FileNotFoundError):
    SimDepthShmSensor(shape, name=missing, required=True).start()

  with pytest.raises(ValueError, match="Invalid POSIX shared-memory name"):
    SimDepthShmSensor(shape, name="../escape", required=True).start()

  block = shared_memory.SharedMemory(create=True, size=64)
  try:
    with pytest.raises(ValueError, match="bytes"):
      SimDepthShmSensor(shape, name=block.name, required=True).start()
  finally:
    block.close()
    block.unlink()
