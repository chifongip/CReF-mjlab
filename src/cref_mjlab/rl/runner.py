"""Custom MJLab OnPolicyRunner for CReF training and ONNX export."""

from __future__ import annotations

from mjlab.rl import MjlabOnPolicyRunner


class CReFOnPolicyRunner(MjlabOnPolicyRunner):
  """On-policy runner preserving environment curricula and CReF ONNX export."""

  export_onnx_on_save: bool = False
