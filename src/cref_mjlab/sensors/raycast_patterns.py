"""Custom MJLab raycast grid patterns with vertical origin offset."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import torch
from mjlab.sensor import GridPatternCfg


@dataclass
class ElevatedGridPatternCfg(GridPatternCfg):
  """Grid raycast pattern whose origins are shifted by ``z_offset`` along +Z.

  Elevating downward-ray origins above the attachment frame avoids starting rays
  inside raised geometry (such as ascending stairs or tall platforms) while leaving
  ``RayCastData.frame_pos_w`` unchanged for ``height_scan`` and foothold framing.
  """

  z_offset: float = 0.0

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate grid ray origins shifted by ``z_offset`` and unit directions."""
    local_offsets, local_directions = super().generate_rays(mj_model, device)
    local_offsets[:, 2] = self.z_offset
    return local_offsets, local_directions
