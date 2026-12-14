"""Solve exact CoM-balanced G1 height postures and inspect them in MuJoCo.

Computes sagittal joint angles (hip_pitch, knee, ankle_pitch) on the exact
``build_g1_spec()`` G1 model such that:
  1. ``pelvis.z - ankle_roll_link.z == target_height`` (matching ``base_height_exp``),
  2. ``hip_pitch + knee + ankle_pitch == 0`` (foot sole 100% level on the ground),
  3. ``subtree_com.x == foot_center.x`` (whole-body CoM centered over the sole).

Usage:
  uv run python scripts/view_height_postures.py                 # interactive viewer (Space cycles)
  uv run python scripts/view_height_postures.py --mode flat     # view a single mode
  uv run python scripts/view_height_postures.py --no-viewer     # print solved poses only
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares

from cref_mjlab.robots.g1 import (
  ALL_JOINT_NAMES,
  G1_MODEL,
  TARGET_BASE_HEIGHT,
  TARGET_FLAT_BASE_HEIGHT,
  build_g1_spec,
)


def _build_viewer_model() -> mujoco.MjModel:
  """Build G1 spec with a visual ground plane for inspection."""
  spec = build_g1_spec(contact_priority=1, enable_self_collisions=False)
  spec.worldbody.add_geom(
    name="ground",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=(5.0, 5.0, 0.05),
    rgba=(0.35, 0.38, 0.42, 1.0),
  )
  return spec.compile()


def _set_pose(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  joint_map: dict[str, float],
  pelvis_id: int,
  ankle_id: int,
  site_id: int,
) -> tuple[float, float, float]:
  """Apply joint angles, place soles flush at z=0, and return (rel_h, sole_h, com_x - sole_x)."""
  data.qpos[:] = 0.0
  data.qpos[3] = 1.0  # identity quaternion (w, x, y, z)
  for jname, val in joint_map.items():
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    data.qpos[model.jnt_qposadr[jid]] = val
  mujoco.mj_forward(model, data)

  # Shift root z so the foot_center sole sits exactly on z = 0.
  sole_z = float(data.site_xpos[site_id, 2])
  data.qpos[2] -= sole_z
  mujoco.mj_forward(model, data)

  rel_h = float(data.xpos[pelvis_id, 2] - data.xpos[ankle_id, 2])
  sole_h = float(data.xpos[pelvis_id, 2] - data.site_xpos[site_id, 2])
  com_err_x = float(data.subtree_com[pelvis_id, 0] - data.site_xpos[site_id, 0])
  return rel_h, sole_h, com_err_x


def solve_balanced_pose(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  target_ankle_height: float,
  pelvis_id: int,
  ankle_id: int,
  site_id: int,
) -> dict[str, float]:
  """Solve exact sagittal IK for ``pelvis.z - ankle.z == target_ankle_height``."""

  def _make_map(hp: float, kn: float, ap: float) -> dict[str, float]:
    return {
      "left_hip_pitch_joint": hp,
      "left_knee_joint": kn,
      "left_ankle_pitch_joint": ap,
      "right_hip_pitch_joint": hp,
      "right_knee_joint": kn,
      "right_ankle_pitch_joint": ap,
    }

  def residual(x: np.ndarray) -> list[float]:
    hp, kn = float(x[0]), float(x[1])
    ap = -(hp + kn)
    rel_h, _, com_err_x = _set_pose(
      model, data, _make_map(hp, kn, ap), pelvis_id, ankle_id, site_id
    )
    return [rel_h - target_ankle_height, com_err_x]

  sol = least_squares(
    residual,
    x0=np.array([-0.30, 0.65]),
    bounds=(np.array([-2.5, 0.0]), np.array([2.5, 2.5])),
    xtol=1e-10,
    ftol=1e-10,
  )
  hp, kn = float(sol.x[0]), float(sol.x[1])
  ap = -(hp + kn)
  return _make_map(round(hp, 4), round(kn, 4), round(ap, 4))


def compute_all_postures(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  flat_height: float,
  rough_height: float,
) -> dict[str, dict[str, float]]:
  """Return standing (g1_model.json), flat, and rough reference poses."""
  pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  ankle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
  site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_center")

  standing_full = dict(zip(ALL_JOINT_NAMES, G1_MODEL["standing_joint_position_rad"], strict=True))
  standing = {
    k: round(float(standing_full[k]), 4)
    for k in (
      "left_hip_pitch_joint",
      "left_knee_joint",
      "left_ankle_pitch_joint",
      "right_hip_pitch_joint",
      "right_knee_joint",
      "right_ankle_pitch_joint",
    )
  }
  flat = solve_balanced_pose(model, data, flat_height, pelvis_id, ankle_id, site_id)
  rough = solve_balanced_pose(model, data, rough_height, pelvis_id, ankle_id, site_id)
  return {"standing": standing, "flat": flat, "rough": rough}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--mode",
    choices=("all", "standing", "flat", "rough"),
    default="all",
    help="Initial posture mode ('all' starts on standing and lets Space cycle).",
  )
  parser.add_argument(
    "--flat-height",
    type=float,
    default=TARGET_FLAT_BASE_HEIGHT,
    help=f"Flat target pelvis-to-ankle height in meters (default: {TARGET_FLAT_BASE_HEIGHT}).",
  )
  parser.add_argument(
    "--rough-height",
    type=float,
    default=TARGET_BASE_HEIGHT,
    help=f"Rough target pelvis-to-ankle height in meters (default: {TARGET_BASE_HEIGHT}).",
  )
  parser.add_argument(
    "--no-viewer",
    action="store_true",
    help="Print solved postures and exit without launching the MuJoCo viewer.",
  )
  args = parser.parse_args()

  model = _build_viewer_model()
  data = mujoco.MjData(model)
  pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
  ankle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
  site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_center")

  postures = compute_all_postures(model, data, args.flat_height, args.rough_height)

  print(
    f"{'Mode':<10} | {'pelvis-ankle':>12} | {'pelvis-sole':>11} | {'com-sole_x':>10} | "
    f"{'hip_pitch':>10} | {'knee (deg)':>14} | {'ankle_pitch (deg)':>18}"
  )
  print("-" * 100)
  for name, jmap in postures.items():
    rel_h, sole_h, com_err_x = _set_pose(model, data, jmap, pelvis_id, ankle_id, site_id)
    hp = jmap["left_hip_pitch_joint"]
    kn = jmap["left_knee_joint"]
    ap = jmap["left_ankle_pitch_joint"]
    print(
      f"{name:<10} | {rel_h:10.4f} m | {sole_h:9.4f} m | {com_err_x:+8.4f} m | "
      f"{hp:+10.4f} | {kn:+7.4f} ({np.degrees(kn):4.1f}) | {ap:+7.4f} ({np.degrees(ap):+5.1f})"
    )

  if args.no_viewer:
    return

  from mujoco import viewer as mj_viewer

  modes = ["standing", "flat", "rough"] if args.mode == "all" else [args.mode]
  idx = [0]

  def apply_current() -> None:
    name = modes[idx[0]]
    rel_h, sole_h, com_err_x = _set_pose(
      model, data, postures[name], pelvis_id, ankle_id, site_id
    )
    print(
      f"\n[Viewer] Showing '{name}' "
      f"(pelvis-ankle={rel_h:.4f} m, pelvis-sole={sole_h:.4f} m, com-sole_x={com_err_x:+.4f} m)"
    )

  def key_callback(keycode: int) -> None:
    if keycode == ord(" ") and len(modes) > 1:
      idx[0] = (idx[0] + 1) % len(modes)
      apply_current()

  apply_current()
  if len(modes) > 1:
    print("Press [Space] in the MuJoCo viewer to cycle: standing -> flat -> rough.")

  with mj_viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer.cam.lookat[:] = [0.0, 0.0, 0.55]
    viewer.cam.distance = 2.0
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -10.0
    while viewer.is_running():
      viewer.sync()
      time.sleep(0.02)


if __name__ == "__main__":
  main()
