"""On-demand BVH raycast sensor excluded from every-step sim.sense() graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.sensor import RayCastData, RayCastSensor, RayCastSensorCfg
from mjlab.utils.lab_api.math import quat_from_matrix
from mujoco_warp._src.ray import _ray_geom_mesh_bvh
from mujoco_warp._src.types import MJ_MAXVAL, vec6

if TYPE_CHECKING:
  pass


@wp.kernel
def _ray_bvh_subset_kernel(
  ngeom: int,
  body_weldid: wp.array[int],
  geom_type: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_matid: wp.array2d[int],
  geom_group: wp.array[int],
  geom_size: wp.array2d[wp.vec3],
  geom_rgba: wp.array2d[wp.vec4],
  mat_rgba: wp.array2d[wp.vec4],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xmat_in: wp.array2d[wp.mat33],
  world_ids: wp.array[int],
  body_excludes: wp.array[int],
  pnt: wp.array2d[wp.vec3],
  vec: wp.array2d[wp.vec3],
  geomgroup: vec6,
  flg_static: bool,
  bvh_id: wp.uint64,
  group_root: wp.array[int],
  enabled_geom_ids: wp.array[int],
  mesh_bvh_id: wp.array[wp.uint64],
  hfield_bvh_id: wp.array[wp.uint64],
  dist_out: wp.array2d[float],
  geomid_out: wp.array2d[int],
  normal_out: wp.array2d[wp.vec3],
):
  """BVH raycast over an arbitrary subset of (world_id, ray_id) pairs."""
  sel_idx, rayid = wp.tid()
  worldid = world_ids[sel_idx]
  ray_origin = pnt[sel_idx, rayid]
  ray_dir = vec[sel_idx, rayid]
  body_exclude = body_excludes[sel_idx]

  min_dist = float(MJ_MAXVAL)
  min_geomid = int(-1)
  min_normal = wp.vec3()

  query = wp.bvh_query_ray(bvh_id, ray_origin, ray_dir, group_root[worldid])
  bounds_nr = int(0)

  while wp.bvh_query_next(query, bounds_nr, min_dist):
    bvh_local = bounds_nr - (worldid * ngeom)
    geomid = enabled_geom_ids[bvh_local]

    dist, normal = _ray_geom_mesh_bvh(
      body_weldid,
      geom_type,
      geom_bodyid,
      geom_dataid,
      geom_matid,
      geom_group,
      geom_size,
      geom_rgba,
      mat_rgba,
      geom_xpos_in,
      geom_xmat_in,
      worldid,
      ray_origin,
      ray_dir,
      geomgroup,
      flg_static,
      body_exclude,
      geomid,
      mesh_bvh_id,
      hfield_bvh_id,
      min_dist,
    )

    if dist >= 0.0 and dist < min_dist:
      min_dist = dist
      min_geomid = geomid
      min_normal = normal

  if min_dist >= MJ_MAXVAL:
    dist_out[sel_idx, rayid] = -1.0
  else:
    dist_out[sel_idx, rayid] = min_dist
  geomid_out[sel_idx, rayid] = min_geomid
  normal_out[sel_idx, rayid] = min_normal


@dataclass
class LazyRayCastSensorCfg(RayCastSensorCfg):
  """RayCastSensorCfg evaluated on demand via ``raycast_subset`` or lazy ``.data``."""

  def build(self) -> LazyRayCastSensor:
    return LazyRayCastSensor(self)


class LazyRayCastSensor(RayCastSensor):
  """RayCastSensor excluded from every-step ``sim.sense()`` graphs.

  During training, ``FootholdPlacementReward`` and ``fcqr_foothold_penalty`` call
  :meth:`raycast_subset` to trace rays only for the active subset of ``(env, foot)``
  pairs (e.g. ~3% lifting-off feet instead of 100% every step). Direct accesses to
  ``.data`` (such as unit tests or debug visualization) lazily populate the full
  ``RayCastData`` on demand and cache it until the next simulation step.
  """

  requires_sensor_context = False

  def __init__(self, cfg: LazyRayCastSensorCfg) -> None:
    super().__init__(cfg)
    self._uniform_frame_type: str | None = None
    self._frame_obj_ids: torch.Tensor | None = None
    self._frame_body_excl: torch.Tensor | None = None

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    frame_types = {ft for ft, _, _ in self._frame_infos}
    self._uniform_frame_type = next(iter(frame_types)) if len(frame_types) == 1 else None
    self._frame_obj_ids = torch.tensor(
      [obj_id for _, obj_id, _ in self._frame_infos], dtype=torch.long, device=device
    )
    if self.cfg.exclude_parent_body:
      body_excl = [body_id for _, _, body_id in self._frame_infos]
    else:
      body_excl = [-1 for _ in self._frame_infos]
    self._frame_body_excl = torch.tensor(body_excl, dtype=torch.int32, device=device)

  def _compute_data(self) -> RayCastData:
    if self._ctx is None:
      raise RuntimeError(
        "LazyRayCastSensor requires a bound SensorContext before accessing .data."
      )
    self.prepare_rays()
    assert self._wp_device is not None
    with wp.ScopedDevice(self._wp_device):
      self.raycast_kernel(rc=self._ctx.render_context)
    self.postprocess_rays()
    return super()._compute_data()

  def _gather_subset_poses(
    self, env_ids: torch.Tensor, frame_ids: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather [M, 3] positions and [M, 3, 3] rotation matrices for (env_ids, frame_ids)."""
    assert self._data is not None and self._frame_obj_ids is not None
    if self._uniform_frame_type == "site":
      obj_ids = self._frame_obj_ids[frame_ids]
      pos = self._data.site_xpos[env_ids, obj_ids]
      mat = self._data.site_xmat[env_ids, obj_ids].view(-1, 3, 3)
      return pos, mat
    if self._uniform_frame_type == "body":
      obj_ids = self._frame_obj_ids[frame_ids]
      pos = self._data.xpos[env_ids, obj_ids]
      mat = self._data.xmat[env_ids, obj_ids].view(-1, 3, 3)
      return pos, mat
    if self._uniform_frame_type == "geom":
      obj_ids = self._frame_obj_ids[frame_ids]
      pos = self._data.geom_xpos[env_ids, obj_ids]
      mat = self._data.geom_xmat[env_ids, obj_ids].view(-1, 3, 3)
      return pos, mat

    # Mixed frame types fallback.
    m_count = int(env_ids.shape[0])
    pos = torch.empty((m_count, 3), dtype=torch.float32, device=env_ids.device)
    mat = torch.empty((m_count, 3, 3), dtype=torch.float32, device=env_ids.device)
    for f_idx, (ftype, obj_id, _) in enumerate(self._frame_infos):
      mask = frame_ids == f_idx
      if not bool(mask.any()):
        continue
      e_sel = env_ids[mask]
      if ftype == "site":
        pos[mask] = self._data.site_xpos[e_sel, obj_id]
        mat[mask] = self._data.site_xmat[e_sel, obj_id].view(-1, 3, 3)
      elif ftype == "body":
        pos[mask] = self._data.xpos[e_sel, obj_id]
        mat[mask] = self._data.xmat[e_sel, obj_id].view(-1, 3, 3)
      else:
        pos[mask] = self._data.geom_xpos[e_sel, obj_id]
        mat[mask] = self._data.geom_xmat[e_sel, obj_id].view(-1, 3, 3)
    return pos, mat

  def raycast_subset(
    self,
    env_ids: torch.Tensor,
    frame_ids: torch.Tensor,
    rc: mjwarp.RenderContext | None = None,
    ray_indices: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cast rays ONLY for the selected ``(env_ids, frame_ids)`` pairs.

    Returns:
      hit_pos_w: ``[M, N_sel, 3]`` hit positions in world frame (ray origin on miss).
      distances: ``[M, N_sel]`` hit distances (``-1.0`` on miss or > ``max_distance``).
      frame_pos_w: ``[M, 3]`` attachment frame world positions.
      frame_quat_w: ``[M, 4]`` attachment frame world quaternions ``(w, x, y, z)``.
    """
    assert self._model is not None and self._data is not None
    assert self._local_offsets is not None and self._local_directions is not None
    assert self._frame_body_excl is not None and self._wp_device is not None

    if rc is None:
      if self._ctx is None:
        raise RuntimeError("LazyRayCastSensor has no RenderContext bound.")
      rc = self._ctx.render_context

    m_count = int(env_ids.shape[0])
    offsets = self._local_offsets if ray_indices is None else self._local_offsets[ray_indices]
    dirs = (
      self._local_directions
      if ray_indices is None
      else self._local_directions[ray_indices]
    )
    n_sel = int(offsets.shape[0])
    device = env_ids.device

    if m_count == 0 or n_sel == 0:
      return (
        torch.empty((m_count, n_sel, 3), dtype=torch.float32, device=device),
        torch.empty((m_count, n_sel), dtype=torch.float32, device=device),
        torch.empty((m_count, 3), dtype=torch.float32, device=device),
        torch.empty((m_count, 4), dtype=torch.float32, device=device),
      )

    frame_pos, frame_mat = self._gather_subset_poses(env_ids, frame_ids)
    rot_mat = self._compute_alignment_rotation(frame_mat)  # [M, 3, 3]

    world_origins = (
      frame_pos.unsqueeze(1) + torch.einsum("mij,nj->mni", rot_mat, offsets)
    ).contiguous()
    world_rays = torch.einsum("mij,nj->mni", rot_mat, dirs).contiguous()

    world_ids_i32 = env_ids.to(dtype=torch.int32).contiguous()
    body_excl_i32 = self._frame_body_excl[frame_ids].contiguous()

    distances = torch.empty((m_count, n_sel), dtype=torch.float32, device=device)
    geomids = torch.empty((m_count, n_sel), dtype=torch.int32, device=device)
    normals = torch.empty((m_count, n_sel, 3), dtype=torch.float32, device=device)

    wp_m = self._model.struct  # type: ignore[attr-defined]
    wp_d = self._data.struct  # type: ignore[attr-defined]

    with wp.ScopedDevice(self._wp_device):
      wp_world_ids = wp.from_torch(world_ids_i32, dtype=wp.int32)
      wp_body_excl = wp.from_torch(body_excl_i32, dtype=wp.int32)
      wp_pnt = wp.from_torch(world_origins, dtype=wp.vec3)
      wp_vec = wp.from_torch(world_rays, dtype=wp.vec3)
      wp_dist = wp.from_torch(distances, dtype=wp.float32)
      wp_geomid = wp.from_torch(geomids, dtype=wp.int32)
      wp_normal = wp.from_torch(normals, dtype=wp.vec3)

      wp.launch(
        _ray_bvh_subset_kernel,
        dim=(m_count, n_sel),
        inputs=[
          rc.bvh_ngeom,
          wp_m.body_weldid,
          wp_m.geom_type,
          wp_m.geom_bodyid,
          wp_m.geom_dataid,
          wp_m.geom_matid,
          wp_m.geom_group,
          wp_m.geom_size,
          wp_m.geom_rgba,
          wp_m.mat_rgba,
          wp_d.geom_xpos,
          wp_d.geom_xmat,
          wp_world_ids,
          wp_body_excl,
          wp_pnt,
          wp_vec,
          self._geomgroup,
          True,
          rc.bvh_id,
          rc.group_root,
          rc.enabled_geom_ids,
          rc.mesh_bvh_id,
          rc.hfield_bvh_id,
        ],
        outputs=[wp_dist, wp_geomid, wp_normal],
      )

    distances.masked_fill_(distances > self.cfg.max_distance, -1.0)
    clamped = distances.clamp(min=0.0)
    hit_pos_w = world_origins + world_rays * clamped.unsqueeze(-1)
    frame_quat_w = quat_from_matrix(frame_mat)
    return hit_pos_w, distances, frame_pos, frame_quat_w
