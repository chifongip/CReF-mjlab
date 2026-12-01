"""Unitree G1 29-DoF robot model builder using native g1_model.json parameters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cref_mjlab.assets import ASSET_ROOT

if TYPE_CHECKING:
  from mjlab.entity import EntityCfg

G1_ASSET_DIR = ASSET_ROOT / "robots" / "g1"
G1_MODEL: dict = json.loads((G1_ASSET_DIR / "g1_model.json").read_text())

ALL_JOINT_NAMES: tuple[str, ...] = tuple(G1_MODEL["joint_names"])
LOWER_BODY_JOINT_NAMES: tuple[str, ...] = tuple(G1_MODEL["lower_body_joint_names"])
UPPER_BODY_JOINT_NAMES: tuple[str, ...] = tuple(G1_MODEL["upper_body_joint_names"])

# Table I hip x/z (roll/yaw) and ankle x (roll) regularization joint subsets.
HIP_XZ_JOINT_NAMES: tuple[str, ...] = (
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
)
ANKLE_X_JOINT_NAMES: tuple[str, ...] = (
  "left_ankle_roll_joint",
  "right_ankle_roll_joint",
)

# Native Unitree G1 standing morphology targets (rounded from standing kinematics).
TARGET_BASE_HEIGHT: float = 0.75
TARGET_FEET_Y_DISTANCE: float = 0.24

# Geometric center of the 4 foot collision spheres in ankle_roll_link frame:
# spheres at x in {-0.05, 0.12}, y in {-0.03, 0.03}, z = -0.03.
FOOT_CENTER_OFFSET: tuple[float, float, float] = (0.035, 0.0, -0.03)

# Waist-mounted cam_front_depth from RPL-mjlab/assets/sim2sim/g1_29dof_freebase.xml:
# <camera name="cam_front_depth" pos="0.15 0.06 0.02" euler="0 -0.2618 -1.57" fovy="69.00" />
CAM_FRONT_DEPTH_POS: tuple[float, float, float] = (0.15, 0.06, 0.02)
CAM_FRONT_DEPTH_QUAT: tuple[float, float, float, float] = (
  0.701336,
  0.092259,
  -0.092333,
  -0.700778,
)
CAM_FRONT_DEPTH_FOVY: float = 69.0


def _parse_origin(element: ET.Element) -> tuple[np.ndarray, Rotation]:
  origin = element.find("origin")
  attrs = {} if origin is None else origin.attrib
  xyz = np.fromstring(attrs.get("xyz", "0 0 0"), sep=" ")
  rot = Rotation.from_euler("xyz", np.fromstring(attrs.get("rpy", "0 0 0"), sep=" "))
  return xyz, rot


def _fmt_vec(values: np.ndarray) -> str:
  return " ".join(str(float(v)) for v in values)


def _extract_inertia(
  inertial: ET.Element, translation: np.ndarray, rotation: Rotation
) -> tuple[float, np.ndarray, np.ndarray]:
  center, orientation = _parse_origin(inertial)
  mass = float(inertial.find("mass").attrib["value"])
  vals = inertial.find("inertia").attrib
  mat = np.array(
    [[float(vals["i" + "".join(sorted((a, b)))]) for b in "xyz"] for a in "xyz"]
  )
  axes = (rotation * orientation).as_matrix()
  return mass, translation + rotation.apply(center), axes @ mat @ axes.T


def _merge_inertia(
  parent: ET.Element,
  child: ET.Element,
  translation: np.ndarray,
  rotation: Rotation,
) -> None:
  child_inertial = child.find("inertial")
  if child_inertial is None:
    return
  parent_inertial = parent.find("inertial")
  if parent_inertial is None:
    return
  m0, c0, i0 = _extract_inertia(parent_inertial, np.zeros(3), Rotation.identity())
  m1, c1, i1 = _extract_inertia(child_inertial, translation, rotation)
  total_mass = m0 + m1
  com = (m0 * c0 + m1 * c1) / total_mass
  inertia = i0 + i1
  for mass, offset in ((m0, c0 - com), (m1, c1 - com)):
    inertia += mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
  parent.remove(parent_inertial)
  merged = ET.SubElement(parent, "inertial")
  ET.SubElement(merged, "origin", xyz=_fmt_vec(com), rpy="0 0 0")
  ET.SubElement(merged, "mass", value=str(total_mass))
  ET.SubElement(
    merged,
    "inertia",
    {
      f"i{a}{b}": str(inertia[i, j])
      for i, a in enumerate("xyz")
      for j, b in enumerate("xyz")
      if j >= i
    },
  )


def _collapse_fixed_leaf_links(urdf: ET.Element) -> None:
  links = {link.attrib["name"]: link for link in urdf.findall("link")}
  joints = urdf.findall("joint")
  parent_links = {joint.find("parent").attrib["link"] for joint in joints}
  for joint in joints:
    if joint.attrib["type"] != "fixed" or joint.get("dont_collapse") == "true":
      continue
    child = links[joint.find("child").attrib["link"]]
    parent = links[joint.find("parent").attrib["link"]]
    if child.attrib["name"] in parent_links:
      raise ValueError("G1 URDF should only collapse fixed leaf links")
    translation, rotation = _parse_origin(joint)
    _merge_inertia(parent, child, translation, rotation)
    for geom in (*child.findall("collision"), *child.findall("visual")):
      xyz, orientation = _parse_origin(geom)
      origin = geom.find("origin")
      if origin is None:
        origin = ET.SubElement(geom, "origin")
      origin.set("xyz", _fmt_vec(translation + rotation.apply(xyz)))
      if np.any(rotation.as_rotvec()):
        origin.set("rpy", _fmt_vec((rotation * orientation).as_euler("xyz")))
      parent.append(geom)
    urdf.remove(child)
    urdf.remove(joint)


# Calibrated primitive collision capsules/spheres (matching g1_29dof_torsobase_popsicle.xml
# geometry in identical pelvis-base link frames) replacing the 24 high-poly STL collision
# meshes for fast physics contacts and CReF Section II.D ray-capsule depth self-occlusion.
_PRIMITIVE_COLLISION_GEOMS: tuple[
  tuple[
    str,
    mujoco.mjtGeom,
    tuple[float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float],
  ],
  ...,
] = (
  ("torso_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.005, 0.0, 0.22), (0.707105, 0.707108, 0.0, 0.0), (0.073, 0.032, 0.0)),
  ("torso_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.005, 0.0, 0.13), (0.707105, 0.707108, 0.0, 0.0), (0.070, 0.028, 0.0)),
  ("torso_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.005, 0.0, 0.06), (0.707105, 0.707108, 0.0, 0.0), (0.065, 0.020, 0.0)),
  ("torso_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.010, 0.0, 0.415), (0.0, 1.0, 0.0, 0.0), (0.068, 0.005, 0.0)),
  ("pelvis", mujoco.mjtGeom.mjGEOM_SPHERE, (0.0, 0.0, -0.08), (1.0, 0.0, 0.0, 0.0), (0.070, 0.0, 0.0)),
  ("left_hip_roll_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.02, 0.0, -0.10), (1.0, 0.0, 0.0, 0.0), (0.050, 0.100, 0.0)),
  ("right_hip_roll_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.02, 0.0, -0.10), (1.0, 0.0, 0.0, 0.0), (0.050, 0.100, 0.0)),
  ("left_knee_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.02, 0.0, -0.10), (1.0, 0.0, 0.0, 0.0), (0.050, 0.100, 0.0)),
  ("right_knee_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.02, 0.0, -0.10), (1.0, 0.0, 0.0, 0.0), (0.050, 0.100, 0.0)),
  ("left_shoulder_yaw_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.0, 0.0, -0.015), (0.0, 1.0, 0.0, 0.0), (0.035, 0.065, 0.0)),
  ("right_shoulder_yaw_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.0, 0.0, -0.015), (0.0, 1.0, 0.0, 0.0), (0.035, 0.065, 0.0)),
  ("left_elbow_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.055, 0.0, -0.01), (0.707105, 0.0, -0.707108, 0.0), (0.035, 0.065, 0.0)),
  ("right_elbow_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.055, 0.0, -0.01), (0.707105, 0.0, -0.707108, 0.0), (0.035, 0.065, 0.0)),
  ("left_wrist_yaw_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.075, 0.0, 0.0), (0.707105, 0.0, -0.707108, 0.0), (0.050, 0.025, 0.0)),
  ("right_wrist_yaw_link", mujoco.mjtGeom.mjGEOM_CAPSULE, (0.075, 0.0, 0.0), (0.707105, 0.0, -0.707108, 0.0), (0.050, 0.025, 0.0)),
)


def build_g1_spec(*, contact_priority: int = 0) -> mujoco.MjSpec:
  """Build Unitree G1 29-DoF MuJoCo spec from the pinned local URDF."""
  urdf_path = ASSET_ROOT / "robots" / G1_MODEL["urdf_file"]
  source = urdf_path.read_bytes()
  if hashlib.sha256(source).hexdigest() != G1_MODEL["urdf_sha256"]:
    raise ValueError(f"G1 URDF checksum mismatch at {urdf_path}")

  urdf = ET.fromstring(source)
  _collapse_fixed_leaf_links(urdf)

  compiler = urdf.find("mujoco/compiler")
  assert compiler is not None
  compiler.set("meshdir", str(urdf_path.parent / "meshes"))
  compiler.set("fusestatic", "false")
  for mesh in urdf.iter("mesh"):
    mesh.set("filename", Path(mesh.attrib["filename"]).name)

  spec = mujoco.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
  spec.body("pelvis").add_freejoint(name="floating_base_joint")

  # Replace the 24 high-poly STL collision meshes with calibrated primitive capsules/spheres
  # while preserving the 8 foot collision spheres and 4 shoulder capsules verbatim.
  mesh_collision_geoms = [
    geom
    for geom in spec.geoms
    if geom.contype and geom.type == mujoco.mjtGeom.mjGEOM_MESH
  ]
  for geom in mesh_collision_geoms:
    spec.delete(geom)

  for body_name, geom_type, pos, quat, size in _PRIMITIVE_COLLISION_GEOMS:
    spec.body(body_name).add_geom(
      type=geom_type,
      pos=pos,
      quat=quat,
      size=size,
      contype=1,
      conaffinity=0,
      group=3,
    )

  # Add foot-center sites and name foot collision geoms for domain randomization.
  for side in ("left", "right"):
    ankle_body = spec.body(f"{side}_ankle_roll_link")
    ankle_body.add_site(
      name=f"{side}_foot_center",
      pos=FOOT_CENTER_OFFSET,
      size=(0.01, 0.01, 0.01),
    )
    col_idx = 0
    for geom in ankle_body.geoms:
      if geom.contype:
        if not geom.name:
          geom.name = f"{side}_foot_collision_{col_idx}"
        col_idx += 1

  for geom in spec.geoms:
    if geom.contype:
      # Place all robot collision geoms in group 3 so group 0 stays strictly terrain-only
      # for raycasts, while cam_front_depth can include group 3 for capsule self-occlusion.
      geom.group = 3
      # Ground affinity enables robot-terrain pairs and excludes self-collisions.
      geom.conaffinity = 0
      geom.priority = contact_priority
      if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE

  return spec


def make_g1_cfg() -> EntityCfg:
  """Create MJLab EntityCfg for Unitree G1 using g1_model.json hardware parameters."""
  from mjlab.actuator import BuiltinMotorActuatorCfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  x, y, z, w = G1_MODEL["root_orientation_xyzw"]
  return EntityCfg(
    spec_fn=build_g1_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=tuple(G1_MODEL["root_position"]),
      rot=(w, x, y, z),
      lin_vel=tuple(G1_MODEL["root_linear_velocity"]),
      ang_vel=tuple(G1_MODEL["root_angular_velocity"]),
      joint_pos=dict(
        zip(ALL_JOINT_NAMES, G1_MODEL["standing_joint_position_rad"], strict=True)
      ),
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=tuple(
        BuiltinMotorActuatorCfg(
          target_names_expr=(name,),
          effort_limit=effort,
          armature=armature,
        )
        for name, effort, armature in zip(
          ALL_JOINT_NAMES,
          G1_MODEL["effort_limits_nm"],
          G1_MODEL["joint_armature"],
          strict=True,
        )
      ),
      soft_joint_pos_limit_factor=float(G1_MODEL["joint_position_soft_limit_factor"]),
    ),
  )
