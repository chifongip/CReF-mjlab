"""CRC32 checksum for Unitree G1 HG LowState packets (pure Python)."""

from __future__ import annotations

from struct import Struct, iter_unpack

# Explicit padding matches the Unitree SDK2 C struct layout (excluding trailing crc).
_LOW_STATE = Struct("<2I2B2xI13fh2x" + "B3x4f2hf7I" * 35 + "40B4I")
_POLYNOMIAL = 0x04C11DB7
_WORD_MASK = 0xFFFFFFFF


def _crc_entry(value: int) -> int:
  crc = value << 24
  for _ in range(8):
    polynomial = _POLYNOMIAL if crc & 0x80000000 else 0
    crc = ((crc << 1) & _WORD_MASK) ^ polynomial
  return crc


_CRC_TABLE = tuple(_crc_entry(value) for value in range(256))


def low_state_crc(state) -> int:
  imu = state.imu_state
  fields = [
    *state.version,
    state.mode_pr,
    state.mode_machine,
    state.tick,
    *imu.quaternion,
    *imu.gyroscope,
    *imu.accelerometer,
    *imu.rpy,
    imu.temperature,
  ]
  for motor in state.motor_state:
    fields.extend(
      (
        motor.mode,
        motor.q,
        motor.dq,
        motor.ddq,
        motor.tau_est,
        *motor.temperature,
        motor.vol,
        *motor.sensor,
        motor.motorstate,
        *motor.reserve,
      )
    )
  fields.extend(state.wireless_remote)
  fields.extend(state.reserve)

  crc = _WORD_MASK
  for (word,) in iter_unpack("<I", _LOW_STATE.pack(*fields)):
    for shift in (24, 16, 8, 0):
      index = (crc >> 24) ^ ((word >> shift) & 0xFF)
      crc = ((crc << 8) & _WORD_MASK) ^ _CRC_TABLE[index]
  return crc
