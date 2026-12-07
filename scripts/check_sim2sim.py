"""Headless closed-loop MuJoCo sim2sim validation for exported CReF ONNX models.

Usage::

    ./sim2sim-env.sh run python scripts/check_sim2sim.py /path/to/model.onnx \
      --output logs/sim2sim/headless.json --steps 250 --stand-steps 50 --speed 0.6
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from cref_mjlab.sim2sim.image_server import ImageServer, MujocoCamera  # noqa: E402
from cref_mjlab.sim2sim.policy import (  # noqa: E402
  ControlMode,
  CReFSim2SimConfig,
  CReFSim2SimPolicy,
  quat_rotate_inverse,
)
from cref_mjlab.sim2sim.run_sim import load_config  # noqa: E402


def run(args: argparse.Namespace, model_path: Path) -> dict:
  config = load_config()
  xml = Path(config["ROBOT_SCENE"])
  mj_model = mujoco.MjModel.from_xml_path(str(xml))
  mj_data = mujoco.MjData(mj_model)
  mj_model.opt.timestep = float(config["SIMULATE_DT"])
  substeps = round(float(config["VIEWER_DT"]) / mj_model.opt.timestep)
  assert (mj_model.nq, mj_model.nv, mj_model.nu) == (36, 35, 29)

  policy = CReFSim2SimPolicy(
    CReFSim2SimConfig(model_path=model_path),
    connect_dds=False,
    connect_depth=False,
  )
  policy.mode = ControlMode.POLICY

  # Spawn standing on the floor or specified coordinates.
  mj_data.qpos[:3] = args.spawn
  mj_data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  mj_data.qpos[7:] = policy.q0_all
  mujoco.mj_forward(mj_model, mj_data)

  kp = policy.kp_base.astype(np.float64)
  kd = policy.kd_base.astype(np.float64)
  limit = np.asarray(config["ROBOT_CFG"]["motor_effort_limit_list"], dtype=np.float64)
  np.testing.assert_allclose(limit, mj_model.actuator_ctrlrange[:, 1])

  cam_cfg = config["ROBOT_CFG"]["cameras"]
  props = cam_cfg["props"]
  cam_names = list(cam_cfg["poses"])
  camera = MujocoCamera(
    mj_model,
    mj_data,
    mj_model.camera(cam_names[0]).id,
    (props["height"], props["width"]),
  )
  post = ImageServer.__new__(ImageServer)
  post.near_clip = float(props["near_clip"])
  post.far_clip = float(props["far_clip"])
  post.if_resize = bool(props["if_resize"])
  post.expected_shape = (int(props["resized_height"]), int(props["resized_width"]))

  # 20 Hz depth at 50 Hz policy -> refresh every 2-3 ticks (50 ms interval).
  depth_period_s = 1.0 / float(props["frame_rate"])
  next_depth_time = 0.0
  depth = np.full((1, 1, props["resized_height"], props["resized_width"]), 0.5, dtype=np.float32)

  root_height: list[float] = []
  depth_variation: list[float] = []
  walk_start_x: float | None = None
  max_action = 0.0
  fall_step: int | None = None
  rows: list[list[float]] = []

  try:
    for tick in range(args.steps):
      sim_time = tick * float(config["VIEWER_DT"])
      if sim_time + 1e-6 >= next_depth_time:
        frame = post._post_process_frame(camera.get_frame())
        assert np.isfinite(frame).all()
        depth = frame[None, None, :, :].astype(np.float32, copy=False)
        depth_variation.append(float(frame.std()))
        next_depth_time += depth_period_s

      if tick < args.stand_steps:
        policy.stand_mode = True
        policy.lin_vel_x = 0.0
        policy.ang_vel_z = 0.0
      else:
        if tick == args.stand_steps:
          walk_start_x = float(mj_data.qpos[0])
        policy.stand_mode = False
        policy.lin_vel_x = float(args.speed)
        policy.ang_vel_z = 0.0

      q_target = policy.infer_target_q(
        base_quat=mj_data.qpos[3:7],
        base_ang_vel=mj_data.qvel[3:6],
        q_all=mj_data.qpos[7:],
        dq_all=mj_data.qvel[6:],
        depth=depth,
      )
      assert np.isfinite(q_target).all()
      max_action = max(max_action, float(np.abs(policy.last_lower_action).max()))

      for _ in range(substeps):
        torque = kp * (q_target - mj_data.qpos[7:]) - kd * mj_data.qvel[6:]
        mj_data.ctrl[:] = np.clip(torque, -limit, limit)
        mujoco.mj_step(mj_model, mj_data)

      assert np.isfinite(mj_data.qpos).all() and np.isfinite(mj_data.qvel).all()
      gravity = quat_rotate_inverse(mj_data.qpos[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32))
      root_height.append(float(mj_data.qpos[2]))
      rows.append([float(mj_data.time), *mj_data.qpos[:3].tolist(), float(gravity[2])])
      if not args.allow_fall and (mj_data.qpos[2] < 0.30 or gravity[2] > -0.4):
        fall_step = tick + 1
        break
  finally:
    camera.release()

  assert depth_variation and min(depth_variation) > 0.0, "Depth frame was constant"
  return {
    "model": model_path.name,
    "scene": xml.name,
    "mujoco": mujoco.__version__,
    "requested_steps": args.steps,
    "completed_steps": len(root_height),
    "fall_step": fall_step,
    "camera_names": cam_names,
    "depth_frames": len(depth_variation),
    "min_depth_frame_std": min(depth_variation),
    "min_root_z": min(root_height),
    "walk_distance_x_m": (
      None if walk_start_x is None else float(mj_data.qpos[0] - walk_start_x)
    ),
    "max_abs_action": max_action,
    "trace_time_x_y_z_gravity_z": rows,
  }


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("model", type=Path, help="Exported CReF ONNX model")
  parser.add_argument("--output", type=Path, required=True, help="Output JSON summary path")
  parser.add_argument("--steps", type=int, default=250, help="Control steps at 50 Hz")
  parser.add_argument("--stand-steps", type=int, default=50, help="Initial standing steps")
  parser.add_argument("--speed", type=float, default=0.6, help="Forward command velocity (m/s)")
  parser.add_argument(
    "--spawn",
    type=float,
    nargs=3,
    default=[0.0, 0.0, 0.8],
    metavar=("X", "Y", "Z"),
    help="Spawn position on flat ground (default: 0.0 0.0 0.8 facing +X)",
  )
  parser.add_argument(
    "--allow-fall",
    action="store_true",
    help="Do not fail exit status if an untrained smoke policy falls",
  )
  args = parser.parse_args()
  if not 0 <= args.stand_steps < args.steps:
    parser.error("--stand-steps must satisfy 0 <= stand-steps < steps")

  result = run(args, args.model)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(json.dumps({k: v for k, v in result.items() if not k.startswith("trace_")}, indent=2))
  if result["fall_step"] is not None and not args.allow_fall:
    raise SystemExit(f"Policy fell at control step {result['fall_step']}")


if __name__ == "__main__":
  main()
