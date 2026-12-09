"""Run the CReF-mjlab MuJoCo sim2sim simulator.

Usage::

    python -m cref_mjlab.sim2sim.run_sim                      # CReF course, Xbox pad on
    python -m cref_mjlab.sim2sim.run_sim --no-joystick        # drive policy via keyboard
    python -m cref_mjlab.sim2sim.run_sim --spawn 9.0 0 0.8    # start directly before platforms

Pair with ``python -m cref_mjlab.sim2sim.run_policy --model-path <model.onnx>``
(DDS domain 0 on ``lo``, depth in ``depth_img_shm``). MuJoCo window: 7/8 raise/lower the
elastic band, 9 toggles/releases it, 3-6 move its anchor, R toggles video recording.
"""

from __future__ import annotations

import os

# Offscreen (camera / video) renderers on EGL, passive viewer on GLFW.
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import logging  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # type: ignore[import-untyped]  # noqa: E402

from cref_mjlab.assets import ASSET_ROOT  # noqa: E402

DEFAULT_CONFIG = ASSET_ROOT / "sim2sim" / "cref_sim2sim.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
  config_path = Path(path)
  with open(config_path) as f:
    config = yaml.safe_load(f)
  scene = Path(config["ROBOT_SCENE"])
  if not scene.is_absolute():
    config["ROBOT_SCENE"] = str((config_path.resolve().parent / scene).resolve())
  else:
    config["ROBOT_SCENE"] = str(scene)
  return config


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
  ap.add_argument("--no-joystick", action="store_true", help="disable Xbox pad (USE_JOYSTICK=false)")
  ap.add_argument("--domain-id", type=int, default=None, help="DDS domain (default: config's 0)")
  ap.add_argument("--shm-name", default="depth_img_shm", help="POSIX depth shared-memory name")
  ap.add_argument(
    "--spawn",
    type=float,
    nargs=3,
    default=None,
    metavar=("X", "Y", "Z"),
    help="pelvis start position; band anchor moves above it (default: 0.0 0.0 0.8)",
  )
  ap.add_argument(
    "--video",
    default="logs/sim2sim/simulation.mp4",
    help="output path for R-toggled follow-camera video",
  )
  ap.add_argument(
    "--no-depth-overlay",
    action="store_true",
    help="hide the top-right cam_front_depth overlay in the MuJoCo viewer",
  )
  ap.add_argument(
    "--no-camera-viz",
    action="store_true",
    help="hide the 3D cam_front_depth camera icon and FOV frustum in the MuJoCo viewer",
  )
  args = ap.parse_args()

  config = load_config(args.config)
  if args.no_joystick:
    config["USE_JOYSTICK"] = False
  if args.domain_id is not None:
    config["DOMAIN_ID"] = args.domain_id
  if args.no_depth_overlay:
    config["SHOW_DEPTH_OVERLAY"] = False
  if args.no_camera_viz:
    config["SHOW_CAMERA_VIZ"] = False
  config["IMG_SHM_NAME"] = args.shm_name

  import mujoco

  from cref_mjlab.sim2sim.simulator import CReFSim2SimSimulator

  simulator = CReFSim2SimSimulator(config, video_path=args.video)
  try:
    if args.spawn is not None:
      simulator.mj_data.qpos[:3] = args.spawn
      mujoco.mj_forward(simulator.mj_model, simulator.mj_data)
      z_offset = float(simulator.elastic_band.point[2]) - 0.8
      simulator.elastic_band.point = np.array(
        [args.spawn[0], args.spawn[1], args.spawn[2] + z_offset],
        dtype=np.float64,
      )

    simulator.sim_thread.start()
    if simulator.record_thread:
      simulator.record_thread.start()
    simulator.cam_thread.start()
    simulator.sim_thread.join()
  except KeyboardInterrupt:
    pass
  finally:
    simulator.viewer.close()
    if simulator.sim_thread.ident is not None:
      simulator.sim_thread.join()
    simulator.server.stop()
    if simulator.cam_thread.ident is not None:
      simulator.cam_thread.join()
    else:
      simulator.server.close()
    if simulator.record_thread and simulator.record_thread.ident is not None:
      simulator.record_thread.join()
    renderer = getattr(simulator, "_gl_prime_renderer", None)
    if renderer is not None:
      renderer.close()


if __name__ == "__main__":
  main()
