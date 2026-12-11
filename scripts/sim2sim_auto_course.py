"""Automated straight-line MuJoCo sim2sim test across all obstacles with optional recording.

Usage::

    ./sim2sim-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.onnx
    ./sim2sim-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.pt --record
    ./sim2sim-env.sh run python scripts/sim2sim_auto_course.py /path/to/model.onnx --viewer --record
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from collections import deque  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from cref_mjlab.sim2sim.image_server import ImageServer, MujocoCamera  # noqa: E402
from cref_mjlab.sim2sim.policy import (  # noqa: E402
  ControlMode,
  CReFSim2SimConfig,
  CReFSim2SimPolicy,
  quat_rotate_inverse,
)
from cref_mjlab.sim2sim.rate_limiter import RateLimiter  # noqa: E402
from cref_mjlab.sim2sim.run_sim import DEFAULT_CONFIG, load_config  # noqa: E402
from cref_mjlab.sim2sim.simulator import (  # noqa: E402
  add_camera_frustum_to_scene,
  depth_to_overlay_rgb,
)

# Straight-line +X obstacle bounds from scene_g1_29dof_cref_terrains.xml.
TERRAIN_SECTIONS = (
  ("stairs_up", 1.50, 3.60),
  ("gaps", 3.60, 6.85),
  ("stairs_down", 6.85, 8.05),
  ("platforms", 9.55, 15.55),
)


def _straight_line_wz(
  quat_wxyz: np.ndarray,
  pos_y: float,
  heading_kp: float,
  lateral_kp: float,
  max_wz: float,
  target_y: float = 0.0,
) -> float:
  """Compute yaw rate steering back to the terrain centerline (``y = target_y``) along +X."""
  if heading_kp <= 0.0:
    return 0.0
  w, x, y, z = (float(v) for v in quat_wxyz[:4])
  yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  max_steer = math.radians(20.0)
  target_yaw = float(np.clip(lateral_kp * (target_y - pos_y), -max_steer, max_steer))
  err = (target_yaw - yaw + math.pi) % (2.0 * math.pi) - math.pi
  return float(np.clip(heading_kp * err, -max_wz, max_wz))


def _composite_overlay(
  frame_rgb: np.ndarray,
  depth_norm: np.ndarray,
  cmd_vel: tuple[float, float, float],
) -> np.ndarray:
  """Paste top-right depth + velocity overlay onto an RGB video frame."""
  out = np.array(frame_rgb, copy=True)
  ov = depth_to_overlay_rgb(depth_norm, scale=4, velocities=cmd_vel)
  oh, ow = ov.shape[:2]
  fh, fw = out.shape[:2]
  margin = 12
  if fw >= ow + margin and fh >= oh + margin:
    out[margin : margin + oh, fw - ow - margin : fw - margin] = ov
  return out


def _resolve_onnx_model(
  model_path: Path,
  tmp_dir: Path,
  task: str | None,
  ablation: str | None,
) -> Path:
  """Validate ``model_path``, auto-exporting ``.pt`` checkpoints into ``tmp_dir``."""
  if not model_path.exists():
    raise SystemExit(f"Model file not found: {model_path}")
  if model_path.suffix.lower() != ".pt":
    return model_path

  repo_root = Path(__file__).resolve().parents[1]
  root_python = repo_root / ".venv" / "bin" / "python"
  export_script = repo_root / "scripts" / "export_onnx.py"
  if not root_python.exists() or not export_script.exists():
    raise SystemExit(
      f"'{model_path.name}' is a PyTorch checkpoint; export it to .onnx first:\n"
      f"  uv run python scripts/export_onnx.py --checkpoint {model_path} --output model.onnx"
    )

  onnx_path = tmp_dir / f"{model_path.stem}.onnx"
  cmd = [
    str(root_python),
    str(export_script),
    "--checkpoint",
    str(model_path),
    "--output",
    str(onnx_path),
  ]
  if task:
    cmd.extend(["--task", task])
  if ablation:
    cmd.extend(["--ablation", ablation])
  print(f"Auto-exporting {model_path.name} -> {onnx_path} ...")
  subprocess.run(cmd, check=True)
  return onnx_path


def _camera_aspect(props: dict) -> float:
  if props.get("if_resize", False):
    w, h = float(props.get("resized_width", 64)), float(props.get("resized_height", 48))
  else:
    w, h = float(props.get("width", 64)), float(props.get("height", 48))
  return w / h if h > 0 else 64.0 / 48.0


def _update_viewer(
  viewer,
  mj_model: mujoco.MjModel,
  mj_data: mujoco.MjData,
  cam_names: tuple[str, ...],
  aspect: float,
  depth_frame: np.ndarray,
  cmd_vel: tuple[float, float, float],
  show_camera_viz: bool,
  show_depth_overlay: bool,
) -> None:
  if show_camera_viz and getattr(viewer, "user_scn", None) is not None:
    with viewer.lock():
      viewer.user_scn.ngeom = 0
      for cname in cam_names:
        add_camera_frustum_to_scene(viewer.user_scn, mj_model, mj_data, cname, aspect=aspect)
  if show_depth_overlay:
    vp = viewer.viewport
    rgb = depth_to_overlay_rgb(depth_frame, scale=4, velocities=cmd_vel)
    oh, ow = rgb.shape[:2]
    if vp.width >= ow + 12 and vp.height >= oh + 12:
      rect = mujoco.MjrRect(
        left=vp.left + vp.width - ow - 12,
        bottom=vp.bottom + vp.height - oh - 12,
        width=ow,
        height=oh,
      )
      viewer.set_images((rect, rgb))
  viewer.sync()


def _record_frame(
  renderer: mujoco.Renderer,
  writer,
  rec_cam: mujoco.MjvCamera,
  rec_opt: mujoco.MjvOption,
  torso_id: int,
  mj_model: mujoco.MjModel,
  mj_data: mujoco.MjData,
  cam_names: tuple[str, ...],
  aspect: float,
  depth_frame: np.ndarray,
  cmd_vel: tuple[float, float, float],
  show_camera_viz: bool,
  show_depth_overlay: bool,
) -> None:
  rec_cam.lookat[:] = mj_data.xpos[torso_id].copy()
  rec_cam.distance, rec_cam.azimuth, rec_cam.elevation = 3.0, 90.0, -20.0
  renderer.update_scene(mj_data, camera=rec_cam, scene_option=rec_opt)
  if show_camera_viz:
    for cname in cam_names:
      add_camera_frustum_to_scene(renderer.scene, mj_model, mj_data, cname, aspect=aspect)
  frame_rgb = renderer.render()
  if show_depth_overlay:
    frame_rgb = _composite_overlay(frame_rgb, depth_frame, cmd_vel)
  writer.append_data(frame_rgb)


def run(args: argparse.Namespace) -> dict:
  config = load_config(args.config)
  mj_model = mujoco.MjModel.from_xml_path(config["ROBOT_SCENE"])
  mj_data = mujoco.MjData(mj_model)
  mj_model.opt.timestep = float(config["SIMULATE_DT"])
  viewer_dt = float(config["VIEWER_DT"])
  substeps = round(viewer_dt / mj_model.opt.timestep)

  policy = CReFSim2SimPolicy(
    CReFSim2SimConfig(model_path=args.model),
    connect_dds=False,
    connect_depth=False,
  )
  policy.mode = ControlMode.POLICY

  mj_data.qpos[:3] = args.spawn
  mj_data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  mj_data.qpos[7:] = policy.q0_all
  mujoco.mj_forward(mj_model, mj_data)

  kp = policy.kp_base.astype(np.float64)
  kd = policy.kd_base.astype(np.float64)
  limit = np.asarray(config["ROBOT_CFG"]["motor_effort_limit_list"], dtype=np.float64)

  cam_cfg = config["ROBOT_CFG"]["cameras"]
  props = cam_cfg["props"]
  cam_names = tuple(cam_cfg["poses"])
  aspect = _camera_aspect(props)
  camera = MujocoCamera(
    mj_model, mj_data, mj_model.camera(cam_names[0]).id, (props["height"], props["width"])
  )
  post = ImageServer.__new__(ImageServer)
  post.near_clip = float(props["near_clip"])
  post.far_clip = float(props["far_clip"])
  post.if_resize = bool(props["if_resize"])
  post.expected_shape = (int(props["resized_height"]), int(props["resized_width"]))

  depth_delay = int(props.get("depth_delay", 0))
  depth_buffer: deque[np.ndarray] = deque(maxlen=depth_delay + 1)
  depth_period_s = 1.0 / float(props["frame_rate"])
  next_depth_time = 0.0
  depth = np.full(
    (1, 1, int(post.expected_shape[0]), int(post.expected_shape[1])), 0.5, dtype=np.float32
  )

  video_path: Path | None = args.video
  if args.record and video_path is None:
    video_path = Path("logs/sim2sim/auto_course.mp4")

  renderer = None
  writer = None
  rec_cam = mujoco.MjvCamera()
  rec_opt = mujoco.MjvOption()
  if video_path is not None:
    import imageio

    mj_model.vis.global_.offwidth = max(int(mj_model.vis.global_.offwidth), 1280)
    mj_model.vis.global_.offheight = max(int(mj_model.vis.global_.offheight), 720)
    renderer = mujoco.Renderer(mj_model, height=720, width=1280)
    mujoco.mjv_defaultCamera(rec_cam)
    mujoco.mjv_defaultOption(rec_opt)
    rec_opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = not args.no_camera_viz
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(video_path), fps=round(1.0 / viewer_dt))

  torso_id = mj_model.body("torso_link").id
  foot_ids = [
    bid
    for name in ("left_ankle_roll_link", "right_ankle_roll_link")
    if (bid := mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
  ]

  # Prime EGL camera renderer before launching GLFW passive viewer.
  camera.get_frame()
  viewer = None
  rate = RateLimiter(1.0 / viewer_dt) if args.viewer else None
  if args.viewer:
    from mujoco import viewer as mj_viewer

    viewer = mj_viewer.launch_passive(mj_model, mj_data, show_left_ui=False, show_right_ui=False)
    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = not args.no_camera_viz
    if not args.no_depth_overlay:
      viewer.set_texts(
        (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, " ", "")
      )

  sections = {
    name: {"x_start": xs, "x_end": xe, "entered": False, "completed": False, "time_s": None}
    for name, xs, xe in TERRAIN_SECTIONS
  }
  max_x, max_abs_y, min_z = float(mj_data.qpos[0]), 0.0, float(mj_data.qpos[2])
  fall_step: int | None = None
  ever_fell = False
  completed_steps = 0
  finish_hold = 25

  try:
    for tick in range(args.max_steps):
      if viewer is not None and not viewer.is_running():
        break

      if tick * viewer_dt + 1e-6 >= next_depth_time:
        frame = post._post_process_frame(camera.get_frame())
        if depth_delay > 0:
          depth_buffer.append(frame.copy())
          frame = depth_buffer[-(depth_delay + 1)] if len(depth_buffer) > depth_delay else depth_buffer[0]
        depth = frame[None, None, :, :].astype(np.float32, copy=False)
        next_depth_time += depth_period_s

      if tick < args.stand_steps:
        policy.stand_mode = True
        policy.lin_vel_x = 0.0
        policy.ang_vel_z = 0.0
      else:
        policy.stand_mode = False
        policy.lin_vel_x = float(np.clip(args.speed, 0.0, policy.config.max_vx))
        policy.ang_vel_z = _straight_line_wz(
          mj_data.qpos[3:7],
          float(mj_data.qpos[1]),
          args.heading_kp,
          args.lateral_kp,
          policy.config.max_wz,
        )

      q_target = policy.infer_target_q(
        base_quat=mj_data.qpos[3:7],
        base_ang_vel=mj_data.qvel[3:6],
        q_all=mj_data.qpos[7:],
        dq_all=mj_data.qvel[6:],
        depth=depth,
      )
      for _ in range(substeps):
        torque = kp * (q_target - mj_data.qpos[7:]) - kd * mj_data.qvel[6:]
        mj_data.ctrl[:] = np.clip(torque, -limit, limit)
        mujoco.mj_step(mj_model, mj_data)

      completed_steps += 1
      x, y, z = float(mj_data.qpos[0]), float(mj_data.qpos[1]), float(mj_data.qpos[2])
      gravity = quat_rotate_inverse(mj_data.qpos[3:7], np.array([0.0, 0.0, -1.0], dtype=np.float32))
      rel_foot_h = z - float(mj_data.xpos[foot_ids, 2].min()) if foot_ids else z
      fell = (
        z < 0.30
        or float(gravity[2]) > -0.4
        or rel_foot_h < 0.35
        or (args.max_lateral_m > 0 and abs(y) > args.max_lateral_m)
      )
      if fell:
        ever_fell = True
        if fall_step is None:
          fall_step = tick + 1

      max_abs_y = max(max_abs_y, abs(y))
      min_z = min(min_z, z)
      if not ever_fell:
        max_x = max(max_x, x)
        for sec in sections.values():
          if x >= sec["x_start"]:
            sec["entered"] = True
          if x >= sec["x_end"] and not sec["completed"]:
            sec["completed"] = True
            sec["time_s"] = float(mj_data.time)

      cmd_vel = policy.effective_velocity_command()
      if viewer is not None:
        _update_viewer(
          viewer,
          mj_model,
          mj_data,
          cam_names,
          aspect,
          depth[0, 0],
          cmd_vel,
          not args.no_camera_viz,
          not args.no_depth_overlay,
        )
      if renderer is not None and writer is not None:
        _record_frame(
          renderer,
          writer,
          rec_cam,
          rec_opt,
          torso_id,
          mj_model,
          mj_data,
          cam_names,
          aspect,
          depth[0, 0],
          cmd_vel,
          not args.no_camera_viz,
          not args.no_depth_overlay,
        )

      if ever_fell and not args.allow_fall:
        break
      if max_x >= args.target_x and not ever_fell:
        finish_hold -= 1
        if finish_hold <= 0:
          break
      if rate is not None:
        rate.sleep()
  finally:
    if viewer is not None:
      viewer.close()
    if writer is not None:
      writer.close()
    if renderer is not None:
      renderer.close()
    camera.release()

  course_completed = max_x >= args.target_x and not ever_fell
  return {
    "passed": course_completed,
    "course_completed": course_completed,
    "completed_steps": completed_steps,
    "elapsed_sim_s": float(mj_data.time),
    "fall_step": fall_step,
    "max_x_m": max_x,
    "max_abs_y_m": max_abs_y,
    "min_root_z": min_z,
    "sections": sections,
    "video_path": None if video_path is None else str(video_path),
  }


def main() -> None:
  ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  ap.add_argument("model", type=Path, help="Exported CReF .onnx model (or .pt checkpoint)")
  ap.add_argument("--task", default=None, help="Optional task ID when passing a .pt checkpoint")
  ap.add_argument(
    "--ablation",
    choices=("full", "no_cross_attn", "no_grf", "no_highway_gate"),
    default=None,
    help="Optional ablation when passing a .pt checkpoint",
  )
  ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Sim2sim YAML config path")
  ap.add_argument("--speed", type=float, default=0.6, help="Forward command velocity (m/s)")
  ap.add_argument("--heading-kp", type=float, default=1.0, help="Yaw hold gain toward +X (0 disables)")
  ap.add_argument(
    "--lateral-kp",
    type=float,
    default=0.8,
    help="Centerline y=0 steering gain (rad/m, 0 disables lateral correction)",
  )
  ap.add_argument("--stand-steps", type=int, default=50, help="Initial standing steps at 50 Hz")
  ap.add_argument("--max-steps", type=int, default=2500, help="Maximum 50 Hz control steps")
  ap.add_argument("--target-x", type=float, default=16.2, help="Finish X past all terrains (m)")
  ap.add_argument("--max-lateral-m", type=float, default=1.2, help="Max |y| corridor bound (<=0 disables)")
  ap.add_argument("--spawn", type=float, nargs=3, default=(0.0, 0.0, 0.8), metavar=("X", "Y", "Z"))
  ap.add_argument("--record", action="store_true", help="Record MP4 to logs/sim2sim/auto_course.mp4")
  ap.add_argument("--video", type=Path, default=None, help="Output MP4 path (enables recording)")
  ap.add_argument("--viewer", action="store_true", help="Show live MuJoCo passive viewer")
  ap.add_argument("--no-depth-overlay", action="store_true", help="Hide top-right depth/velocity overlay")
  ap.add_argument("--no-camera-viz", action="store_true", help="Hide 3D cam_front_depth frustum")
  ap.add_argument("--output", type=Path, default=None, help="Optional JSON summary output path")
  ap.add_argument("--allow-fall", action="store_true", help="Exit 0 even if policy falls/incomplete")
  args = ap.parse_args()
  if not 0 <= args.stand_steps < args.max_steps:
    ap.error("--stand-steps must satisfy 0 <= stand-steps < max-steps")

  with tempfile.TemporaryDirectory() as tmp_dir:
    args.model = _resolve_onnx_model(args.model, Path(tmp_dir), args.task, args.ablation)
    result = run(args)
  if args.output is not None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))
  if not result["passed"] and not args.allow_fall:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
