"""Read-only POSIX shared-memory depth reader (no producer unlink on exit)."""

from __future__ import annotations

import logging
from mmap import ACCESS_READ, mmap
from os import fstat
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class SimDepthShmSensor:
  """Reads ``[N, 1, H, W]`` float32 depth frames from ``/dev/shm/<name>`` via ``mmap``."""

  def __init__(
    self,
    shape: tuple[int, ...] = (1, 1, 48, 64),
    name: str = "depth_img_shm",
    required: bool = True,
    default_value: float = 0.5,
  ) -> None:
    self._shape = tuple(int(dim) for dim in shape)
    self._name = name
    self._required = required
    self._default = np.full(self._shape, default_value, dtype=np.float32)
    self._shm: mmap | None = None
    self._array: np.ndarray | None = None

  @property
  def shape(self) -> tuple[int, ...]:
    return self._shape

  def start(self) -> None:
    name = self._name.removeprefix("/")
    if not name or name in (".", "..") or "/" in name:
      raise ValueError(f"Invalid POSIX shared-memory name: {self._name!r}")
    path = Path("/dev/shm") / name
    try:
      with path.open("rb") as stream:
        size = fstat(stream.fileno()).st_size
        expected = self._default.nbytes
        if size != expected:
          raise ValueError(
            f"Depth shared memory '{self._name}' is {size} bytes but needs "
            f"{expected} for {self._shape}"
          )
        self._shm = mmap(stream.fileno(), expected, access=ACCESS_READ)
    except FileNotFoundError:
      if self._required:
        raise FileNotFoundError(
          f"Depth shared memory '{self._name}' not found. Start the simulator before the policy."
        ) from None
      logger.warning(f"[SimDepthShmSensor] '{self._name}' not found — serving default depth frames")
      self._shm = None
      self._array = None
      return

    self._array = np.ndarray(self._shape, dtype=np.float32, buffer=self._shm)
    logger.info(f"[SimDepthShmSensor] attached to '{self._name}' shape={self._shape}")

  def get_latest(self) -> np.ndarray:
    if self._array is None:
      return self._default.copy()
    return self._array.copy()

  def stop(self) -> None:
    self._array = None
    if self._shm is not None:
      self._shm.close()
      self._shm = None
