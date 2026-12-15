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

# Unitree G1 locomotion morphology targets:
# Straight-leg pelvis-to-ankle height is 0.757 m (nominal standing q0 = 0.7492 m);
# 0.72 m on flat encourages natural stance knee flexion instead of locked
# straight-leg walking, 0.70 m on obstacles (~0.735 m pelvis-to-sole) leaves
# athletic knee-bend headroom for stairs/gaps/platforms, and 0.7492 m aligns
# zero-velocity standing with STANDING_POSE_REF.
TARGET_BASE_HEIGHT: float = 0.70
TARGET_FLAT_BASE_HEIGHT: float = 0.72
TARGET_STANDING_BASE_HEIGHT: float = 0.7492
TARGET_FEET_Y_DISTANCE: float = 0.24

# Lower-body reference poses for VariablePosturePenalty (declared together for clarity):
# - STANDING_POSE_REF: nominal upright standing pose from g1_model.json (pelvis-to-ankle
#   0.7492 m: hip_pitch=-0.10, knee=+0.30, ankle_pitch=-0.20).
# - FLAT_WALK_POSE_REF: exact CoM-balanced sagittal IK pose on build_g1_spec() matching
#   TARGET_FLAT_BASE_HEIGHT = 0.7200 m with level soles (hip_pitch + knee + ankle_pitch = 0)
#   and whole-body CoM centered over foot_center.
# - ROUGH_WALK_POSE_REF: exact CoM-balanced sagittal IK pose matching
#   TARGET_BASE_HEIGHT = 0.7000 m for obstacle terrain.
_STANDING_FULL_POS: dict[str, float] = dict(
  zip(ALL_JOINT_NAMES, G1_MODEL["standing_joint_position_rad"], strict=True)
)
STANDING_POSE_REF: dict[str, float] = {
  name: round(float(_STANDING_FULL_POS[name]), 4) for name in LOWER_BODY_JOINT_NAMES
}
FLAT_WALK_POSE_REF: dict[str, float] = {
  **{name: 0.0 for name in LOWER_BODY_JOINT_NAMES},
  "left_hip_pitch_joint": -0.3245,
  "left_knee_joint": 0.6851,
  "left_ankle_pitch_joint": -0.3606,
  "right_hip_pitch_joint": -0.3245,
  "right_knee_joint": 0.6851,
  "right_ankle_pitch_joint": -0.3606,
}
ROUGH_WALK_POSE_REF: dict[str, float] = {
  **{name: 0.0 for name in LOWER_BODY_JOINT_NAMES},
  "left_hip_pitch_joint": -0.4129,
  "left_knee_joint": 0.8529,
  "left_ankle_pitch_joint": -0.4400,
  "right_hip_pitch_joint": -0.4129,
  "right_knee_joint": 0.8529,
  "right_ankle_pitch_joint": -0.4400,
}

# Geometric center of the 7 foot collision capsules in ankle_roll_link frame
# (matching left_foot/right_foot site in unitree_g1/xmls/g1.xml; capsules at z = -0.025
# with radius 0.01 place the sole plane at z = -0.035).
FOOT_CENTER_OFFSET: tuple[float, float, float] = (0.04, 0.0, -0.035)

# Forward-facing torso depth camera at 50 deg downward pitch (CReF Sec. III.A):
# optical axis (-Z_cam) = [cos(50 deg), 0, -sin(50 deg)] = [0.642788, 0.0, -0.766044].
CAM_FRONT_DEPTH_POS: tuple[float, float, float] = (0.15, 0.06, 0.02)
CAM_FRONT_DEPTH_QUAT: tuple[float, float, float, float] = (
  0.664463,
  0.241845,
  -0.241845,
  -0.664463,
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


# Collision primitives matching AMP_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml
# (19 body/limb capsules & spheres + 14 foot capsules, replacing all URDF collision geoms)
# for accurate sole contact geometry, fast GPU physics, and CReF Sec. II.D depth self-occlusion.
_BODY_COLLISION_GEOMS: tuple[
  tuple[
    str,
    str,
    mujoco.mjtGeom,
    float,
    tuple[float, float, float] | None,
    tuple[float, float, float, float, float, float] | None,
  ],
  ...,
] = (
  ("pelvis", "pelvis_collision", mujoco.mjtGeom.mjGEOM_SPHERE, 0.07, (0.0, 0.0, -0.08), None),
  ("left_hip_roll_link", "left_hip_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.06, None, (0.02, 0.0, 0.0, 0.02, 0.0, -0.08)),
  ("left_hip_yaw_link", "left_thigh_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.055, None, (0.0, 0.0, -0.03, -0.06, 0.0, -0.17)),
  ("left_knee_link", "left_shin_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.045, None, (0.01, 0.0, 0.0, 0.01, 0.0, -0.15)),
  ("left_knee_link", "left_linkage_brace_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.03, None, (0.01, 0.0, -0.2, 0.01, 0.0, -0.28)),
  ("right_hip_roll_link", "right_hip_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.06, None, (0.02, 0.0, 0.0, 0.02, 0.0, -0.08)),
  ("right_hip_yaw_link", "right_thigh_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.055, None, (0.0, 0.0, -0.03, -0.06, 0.0, -0.17)),
  ("right_knee_link", "right_shin_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.045, None, (0.01, 0.0, 0.0, 0.01, 0.0, -0.15)),
  ("right_knee_link", "right_linkage_brace_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.03, None, (0.01, 0.0, -0.2, 0.01, 0.0, -0.28)),
  ("torso_link", "torso_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.09, None, (0.01, 0.0, 0.08, 0.01, 0.0, 0.2)),
  ("torso_link", "head_collision", mujoco.mjtGeom.mjGEOM_SPHERE, 0.06, (0.0, 0.0, 0.43), None),
  ("left_shoulder_yaw_link", "left_shoulder_yaw_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (0.0, 0.0, -0.08, 0.0, 0.0, 0.05)),
  ("left_elbow_link", "left_elbow_yaw_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (-0.01, 0.0, -0.01, 0.08, 0.0, -0.01)),
  ("left_wrist_pitch_link", "left_wrist_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (-0.01, 0.0, 0.0, 0.06, 0.0, 0.0)),
  ("left_wrist_yaw_link", "left_hand_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (0.07, 0.0, 0.0, 0.15, -0.02, 0.0)),
  ("right_shoulder_yaw_link", "right_shoulder_yaw_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (0.0, 0.0, -0.08, 0.0, 0.0, 0.05)),
  ("right_elbow_link", "right_elbow_yaw_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (-0.01, 0.0, -0.01, 0.08, 0.0, -0.01)),
  ("right_wrist_pitch_link", "right_wrist_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (-0.01, 0.0, 0.0, 0.06, 0.0, 0.0)),
  ("right_wrist_yaw_link", "right_hand_collision", mujoco.mjtGeom.mjGEOM_CAPSULE, 0.035, None, (0.07, 0.0, 0.0, 0.15, 0.02, 0.0)),
)

_FOOT_CAPSULE_RADIUS: float = 0.01
_FOOT_COLLISION_GEOMS: tuple[
  tuple[str, str, tuple[float, float, float, float, float, float]],
  ...,
] = (
  ("left_ankle_roll_link", "left_foot1_collision", (0.1, -0.026, -0.025, 0.05, -0.027, -0.025)),
  ("left_ankle_roll_link", "left_foot2_collision", (-0.044, -0.018, -0.025, 0.123, -0.018, -0.025)),
  ("left_ankle_roll_link", "left_foot3_collision", (-0.052, -0.01, -0.025, 0.13, -0.01, -0.025)),
  ("left_ankle_roll_link", "left_foot4_collision", (-0.054, 0.0, -0.025, 0.132, 0.0, -0.025)),
  ("left_ankle_roll_link", "left_foot5_collision", (-0.052, 0.01, -0.025, 0.13, 0.01, -0.025)),
  ("left_ankle_roll_link", "left_foot6_collision", (-0.044, 0.018, -0.025, 0.123, 0.018, -0.025)),
  ("left_ankle_roll_link", "left_foot7_collision", (0.1, 0.026, -0.025, 0.05, 0.026, -0.025)),
  ("right_ankle_roll_link", "right_foot1_collision", (0.1, -0.026, -0.025, 0.05, -0.026, -0.025)),
  ("right_ankle_roll_link", "right_foot2_collision", (-0.044, -0.018, -0.025, 0.123, -0.018, -0.025)),
  ("right_ankle_roll_link", "right_foot3_collision", (-0.052, -0.01, -0.025, 0.13, -0.01, -0.025)),
  ("right_ankle_roll_link", "right_foot4_collision", (-0.054, 0.0, -0.025, 0.132, 0.0, -0.025)),
  ("right_ankle_roll_link", "right_foot5_collision", (-0.052, 0.01, -0.025, 0.13, 0.01, -0.025)),
  ("right_ankle_roll_link", "right_foot6_collision", (-0.044, 0.018, -0.025, 0.123, 0.018, -0.025)),
  ("right_ankle_roll_link", "right_foot7_collision", (0.1, 0.026, -0.025, 0.05, 0.026, -0.025)),
)

_CONTACT_EXCLUDES: tuple[tuple[str, str], ...] = (
  ("left_elbow_link", "left_wrist_pitch_link"),
  ("right_elbow_link", "right_wrist_pitch_link"),
  ("pelvis", "right_hip_roll_link"),
  ("pelvis", "left_hip_roll_link"),
)


def build_g1_spec(
  *,
  contact_priority: int = 1,
  enable_self_collisions: bool = True,
) -> mujoco.MjSpec:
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

  # Remove all URDF collision geoms (STL meshes, shoulder cylinders, and foot spheres)
  # and replace them with the calibrated primitive capsules/spheres from unitree_g1/xmls/g1.xml.
  for geom in [geom for geom in spec.geoms if geom.contype]:
    spec.delete(geom)

  conaffinity = 1 if enable_self_collisions else 0
  # Place all robot collision geoms in group 3 so group 0 stays strictly terrain-only
  # for raycasts, while cam_front_depth includes group 3 for capsule self-occlusion.
  for body_name, geom_name, geom_type, radius, pos, fromto in _BODY_COLLISION_GEOMS:
    geom_kwargs: dict[str, object] = {
      "name": geom_name,
      "type": geom_type,
      "size": (radius, 0.0, 0.0),
      "contype": 1,
      "conaffinity": conaffinity,
      "condim": 1,
      "priority": 0,
      "group": 3,
    }
    if pos is not None:
      geom_kwargs["pos"] = pos
    if fromto is not None:
      geom_kwargs["fromto"] = fromto
    spec.body(body_name).add_geom(**geom_kwargs)

  for body_name, geom_name, fromto in _FOOT_COLLISION_GEOMS:
    spec.body(body_name).add_geom(
      name=geom_name,
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      size=(_FOOT_CAPSULE_RADIUS, 0.0, 0.0),
      fromto=fromto,
      contype=1,
      conaffinity=conaffinity,
      condim=3,
      priority=contact_priority,
      friction=(0.6, 0.005, 0.0001),
      group=3,
    )

  for body1, body2 in _CONTACT_EXCLUDES:
    spec.add_exclude(bodyname1=body1, bodyname2=body2)

  # Add foot-center sites for foothold point-cloud raycasts and touchdown geometry.
  for side in ("left", "right"):
    spec.body(f"{side}_ankle_roll_link").add_site(
      name=f"{side}_foot_center",
      pos=FOOT_CENTER_OFFSET,
      size=(0.01, 0.01, 0.01),
    )

  return spec


def build_g1_sim2sim_spec(
  *,
  root_pos: tuple[float, float, float] = (0.0, 0.0, 0.8),
) -> mujoco.MjSpec:
  """Build the standalone MuJoCo sim2sim G1 spec directly from ``build_g1_spec()``.

  Aligns kinematics, inertias, 33 analytic collision primitives (including 7 sole
  capsules per foot), 4 contact excludes, joint armatures, 29 motor effort limits,
  and ``cam_front_depth`` 1-to-1 with CReF training.
  """
  spec = build_g1_spec(contact_priority=1, enable_self_collisions=True)
  spec.modelname = "g1_29dof_cref"
  spec.body("pelvis").pos = root_pos

  # Apply joint armatures and 29 effort-limited motor actuators from g1_model.json.
  joints_by_name = {j.name: j for j in spec.joints}
  for name, effort, armature in zip(
    ALL_JOINT_NAMES,
    G1_MODEL["effort_limits_nm"],
    G1_MODEL["joint_armature"],
    strict=True,
  ):
    joints_by_name[name].armature = float(armature)
    act = spec.add_actuator()
    act.name = name.removesuffix("_joint")
    act.trntype = mujoco.mjtTrn.mjTRN_JOINT
    act.target = name
    act.ctrllimited = True
    act.ctrlrange = (-float(effort), float(effort))

  # Remove training-only foot raycast sites so they do not appear as spheres in the viewer.
  for site in list(spec.sites):
    spec.delete(site)

  # Attach CReF's single front depth camera (50 deg downward pitch, fovy 69 deg).
  spec.body("torso_link").add_camera(
    name="cam_front_depth",
    pos=CAM_FRONT_DEPTH_POS,
    quat=CAM_FRONT_DEPTH_QUAT,
    fovy=CAM_FRONT_DEPTH_FOVY,
  )

  return spec


def export_g1_sim2sim_xml(
  output_path: Path,
  *,
  root_pos: tuple[float, float, float] = (0.0, 0.0, 0.8),
  meshdir: str = "../robots/g1/meshes",
) -> Path:
  """Serialize ``build_g1_sim2sim_spec()`` to a portable MJCF with relative ``meshdir``."""
  spec = build_g1_sim2sim_spec(root_pos=root_pos)
  spec.compile()
  xml = spec.to_xml()
  abs_meshdir = str((ASSET_ROOT / "robots" / G1_MODEL["urdf_file"]).parent / "meshes")
  xml = xml.replace(f'meshdir="{abs_meshdir}"', f'meshdir="{meshdir}"')
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(xml)
  return output_path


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
