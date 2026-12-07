"""Run the standalone CReF sim2sim policy against ``python -m cref_mjlab.sim2sim.run_sim``.

Usage::

    python -m cref_mjlab.sim2sim.run_policy --model-path /path/to/model.onnx
    python -m cref_mjlab.sim2sim.run_policy --model-path /path/to/model.onnx --input keyboard
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cref_mjlab.sim2sim.policy import CReFSim2SimConfig, CReFSim2SimPolicy


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("--model-path", type=Path, required=True, help="Path to exported CReF .onnx")
  ap.add_argument(
    "--input",
    choices=("joystick", "keyboard"),
    default="joystick",
    help="Control input source (default: joystick via rt/wirelesscontroller)",
  )
  ap.add_argument("--domain-id", type=int, default=0, help="DDS domain ID (default: 0)")
  ap.add_argument("--interface", default="lo", help="DDS network interface (default: lo)")
  ap.add_argument("--shm-name", default="depth_img_shm", help="POSIX depth shared-memory name")
  ap.add_argument("--rl-rate", type=float, default=50.0, help="Policy control rate in Hz")
  ap.add_argument("--max-vx", type=float, default=1.0, help="Maximum forward speed (m/s)")
  ap.add_argument("--max-wz", type=float, default=0.5, help="Maximum yaw rate (rad/s)")
  ap.add_argument(
    "--allow-missing-depth",
    action="store_true",
    help="Serve default 0.5 depth frames if shared memory is not yet created",
  )
  args = ap.parse_args()

  cfg = CReFSim2SimConfig(
    model_path=args.model_path,
    input_mode=args.input,
    domain_id=args.domain_id,
    interface=args.interface,
    shm_name=args.shm_name,
    depth_required=not args.allow_missing_depth,
    rl_rate=args.rl_rate,
    max_vx=args.max_vx,
    max_wz=args.max_wz,
  )
  policy = CReFSim2SimPolicy(cfg)
  policy.run()


if __name__ == "__main__":
  main()
