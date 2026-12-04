"""True 20 Hz selective depth rendering and zero-copy depth observation runtime hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco_warp as mjwarp
import torch
import warp as wp
from mujoco_warp._src.render import _make_cast_ray
from mujoco_warp._src.types import MJ_MAXVAL

from cref_mjlab.sensors.depth_buffer import DepthObservationTerm

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor.sensor_context import SensorContext

_SELECTED_DEPTH_KERNELS: dict[tuple[int, ...], wp.Kernel] = {}


def _get_selected_depth_kernel(geom_ray_types: tuple[int, ...]) -> wp.Kernel:
  key = tuple(geom_ray_types)
  kernel = _SELECTED_DEPTH_KERNELS.get(key)
  if kernel is not None:
    return kernel

  cast_ray = _make_cast_ray(key, first_hit=False)

  @wp.kernel(module="unique")
  def _render_depth_selected_worlds_kernel(
    # Model:
    geom_type: wp.array[int],
    geom_dataid: wp.array2d[int],
    geom_matid: wp.array2d[int],
    geom_size: wp.array2d[wp.vec3],
    geom_rgba: wp.array2d[wp.vec4],
    flex_vertadr: wp.array[int],
    flex_edge: wp.array[wp.vec2i],
    flex_radius: wp.array[float],
    mat_rgba: wp.array2d[wp.vec4],
    # Data:
    geom_xpos_in: wp.array2d[wp.vec3],
    geom_xmat_in: wp.array2d[wp.mat33],
    cam_xpos_in: wp.array2d[wp.vec3],
    cam_xmat_in: wp.array2d[wp.mat33],
    flexvert_xpos_in: wp.array2d[wp.vec3],
    # RenderContext:
    bvh_ngeom: int,
    bvh_nflexgeom: int,
    mujoco_cam_id: int,
    depth_adr_cam: int,
    ray_base: int,
    ray: wp.array[wp.vec3],
    ray_offset: wp.array[wp.vec3],
    has_ortho: bool,
    zfar: float,
    enable_backface_culling: bool,
    bvh_id: wp.uint64,
    group_root: wp.array[int],
    flex_bvh_id: wp.array[wp.uint64],
    flex_group_root: wp.array2d[int],
    enabled_geom_ids: wp.array[int],
    mesh_bvh_id: wp.array[wp.uint64],
    hfield_bvh_id: wp.array[wp.uint64],
    flex_rgba: wp.array[wp.vec4],
    flex_geom_flexid: wp.array[int],
    flex_geom_edgeid: wp.array[int],
    # Selected worlds:
    world_ids: wp.array[int],
    # Output:
    depth_out: wp.array2d[float],
  ):
    """Bit-exact planar depth rendering for a selected subset of worlds."""
    sel_idx, rayid_local = wp.tid()
    worldid = world_ids[sel_idx]

    ray_dir_local_cam = ray[ray_base + rayid_local]
    cam_mat_world = cam_xmat_in[worldid, mujoco_cam_id]
    ray_origin_world = cam_xpos_in[worldid, mujoco_cam_id]
    if has_ortho:
      ray_origin_world += cam_mat_world @ ray_offset[ray_base + rayid_local]
    ray_dir_world = cam_mat_world @ ray_dir_local_cam

    if zfar > 0.0:
      max_cam_dist = zfar / wp.max(-ray_dir_local_cam[2], 1e-6)
    else:
      max_cam_dist = float(MJ_MAXVAL)

    geom_id, dist, _normal, _u, _v, _f, _mesh_id = cast_ray(
      geom_type,
      geom_dataid,
      geom_matid,
      geom_size,
      geom_rgba,
      flex_vertadr,
      flex_edge,
      flex_radius,
      mat_rgba,
      geom_xpos_in,
      geom_xmat_in,
      flexvert_xpos_in,
      bvh_id,
      group_root[worldid],
      worldid,
      bvh_ngeom,
      bvh_nflexgeom,
      enabled_geom_ids,
      mesh_bvh_id,
      hfield_bvh_id,
      flex_rgba,
      flex_geom_flexid,
      flex_geom_edgeid,
      flex_bvh_id,
      flex_group_root,
      ray_origin_world,
      ray_dir_world,
      max_cam_dist,
      enable_backface_culling,
    )

    if zfar > 0.0:
      if geom_id != -1 and (dist * -ray_dir_local_cam[2]) > zfar:
        geom_id = -1

    if geom_id == -1:
      depth_out[worldid, depth_adr_cam + rayid_local] = 0.0
    else:
      depth_out[worldid, depth_adr_cam + rayid_local] = dist * -ray_dir_local_cam[2]

  _SELECTED_DEPTH_KERNELS[key] = _render_depth_selected_worlds_kernel
  return _render_depth_selected_worlds_kernel


def render_depth_selected_worlds(
  wp_model: mjwarp.Model,
  wp_data: mjwarp.Data,
  rc: mjwarp.RenderContext,
  mujoco_cam_id: int,
  depth_adr_cam: int,
  num_pixels: int,
  world_ids: torch.Tensor,
  wp_device: wp.context.Device,
  ray_base: int = 0,
) -> None:
  """Render planar depth into ``rc.depth_data`` ONLY for ``world_ids``."""
  m_worlds = int(world_ids.shape[0])
  if m_worlds == 0:
    return
  kernel = _get_selected_depth_kernel(tuple(rc.geom_ray_types))
  world_ids_i32 = world_ids.to(dtype=torch.int32).contiguous()
  with wp.ScopedDevice(wp_device):
    wp_world_ids = wp.from_torch(world_ids_i32, dtype=wp.int32)
    wp.launch(
      kernel,
      dim=(m_worlds, num_pixels),
      inputs=[
        wp_model.geom_type,
        wp_model.geom_dataid,
        wp_model.geom_matid,
        wp_model.geom_size,
        wp_model.geom_rgba,
        wp_model.flex_vertadr,
        wp_model.flex_edge,
        wp_model.flex_radius,
        wp_model.mat_rgba,
        wp_data.geom_xpos,
        wp_data.geom_xmat,
        wp_data.cam_xpos,
        wp_data.cam_xmat,
        wp_data.flexvert_xpos,
        rc.bvh_ngeom,
        rc.bvh_nflexgeom,
        mujoco_cam_id,
        depth_adr_cam,
        ray_base,
        rc.ray,
        rc.ray_offset,
        bool(rc.has_orthographic_camera),
        float(rc.zfar),
        bool(rc.enable_backface_culling),
        rc.bvh_id,
        rc.group_root,
        rc.flex_bvh_id,
        rc.flex_group_root,
        rc.enabled_geom_ids,
        rc.mesh_bvh_id,
        rc.hfield_bvh_id,
        rc.flex_rgba,
        rc.flex_geom_flexid,
        rc.flex_geom_edgeid,
        wp_world_ids,
      ],
      outputs=[rc.depth_data],
      block_dim=wp_model.block_dim.render,
    )


def find_depth_obs_term(env: ManagerBasedRlEnv) -> DepthObservationTerm | None:
  """Locate the DepthObservationTerm registered in ``env.observation_manager``."""
  obs_mgr = getattr(env, "observation_manager", None)
  if obs_mgr is None:
    return None
  for term_cfgs in obs_mgr._group_obs_class_term_cfgs.values():
    for term_cfg in term_cfgs:
      if isinstance(term_cfg.func, DepthObservationTerm):
        return term_cfg.func
  return None


def _can_use_selective_depth(ctx: SensorContext, sensor_name: str) -> bool:
  rc = ctx.render_context
  if len(ctx.camera_sensors) != 1:
    return False
  cam = ctx.camera_sensors[0]
  if cam.cfg.name != sensor_name:
    return False
  if cam.cfg.data_types != ("depth",):
    return False
  if not rc.use_precomputed_rays or rc.samples_per_pixel != 1 or rc.splat_count != 0:
    return False
  return ctx._depth_adr_np is not None and ctx._depth_adr_np[0] >= 0


def install_selective_depth_runtime(
  env: ManagerBasedRlEnv,
  enable_zero_copy_obs: bool = True,
  enable_selective_sense: bool = True,
) -> DepthObservationTerm | None:
  """Install zero-copy depth observation and true 20 Hz selective ``sim.sense()`` hooks.

  All hooks are attached to the ``ManagerBasedRlEnv`` / ``Simulation`` instances without
  modifying ``mjlab`` source code and are safe to call multiple times (idempotent).
  """
  depth_term = find_depth_obs_term(env)
  if depth_term is None:
    return None

  # 1. Zero-copy ping-pong fast-path for single-term "depth" observation group.
  obs_mgr = env.observation_manager
  if enable_zero_copy_obs and not getattr(obs_mgr, "_cref_zero_copy_depth_installed", False):
    group_name = "depth"
    if group_name in obs_mgr._group_obs_term_cfgs:
      term_cfgs = obs_mgr._group_obs_term_cfgs[group_name]
      group_cfg = obs_mgr.cfg[group_name]
      if (
        len(term_cfgs) == 1
        and term_cfgs[0].func is depth_term
        and term_cfgs[0].noise is None
        and term_cfgs[0].clip is None
        and term_cfgs[0].scale is None
        and term_cfgs[0].history_length == 0
        and term_cfgs[0].delay_max_lag == 0
        and group_cfg.nan_policy == "disabled"
        and group_cfg.concatenate_terms
      ):
        orig_compute_group = obs_mgr.compute_group
        depth_params = term_cfgs[0].params

        def _fast_compute_group(
          g_name: str,
          update_history: bool = False,
          env_ids: torch.Tensor | None = None,
        ):
          if g_name == group_name:
            return depth_term(env, **depth_params)
          return orig_compute_group(g_name, update_history=update_history, env_ids=env_ids)

        obs_mgr.compute_group = _fast_compute_group  # type: ignore[method-assign]
        obs_mgr._cref_zero_copy_depth_installed = True  # type: ignore[attr-defined]

  # 2. Selective 20 Hz depth rendering hook on env.sim.sense().
  sim = env.sim
  ctx = getattr(sim, "_sensor_context", None)
  if (
    enable_selective_sense
    and ctx is not None
    and depth_term.sync_phase
    and _can_use_selective_depth(ctx, depth_term.sensor_name)
    and not getattr(sim, "_cref_selective_sense_installed", False)
  ):
    orig_sense = sim.sense
    state: dict[str, object] = {
      "no_cam_graph": None,
      "captured_for_sense_graph": None,
      "last_sensed_step": int(depth_term._last_step_counter),
    }

    def _run_no_cam_kernel() -> None:
      cur_ctx = sim._sensor_context
      assert cur_ctx is not None
      rc = cur_ctx.render_context
      mjwarp.refit_bvh(sim.wp_model, sim.wp_data, rc)
      for ray_sns in cur_ctx.raycast_sensors:
        ray_sns.raycast_kernel(rc=rc)

    def _ensure_no_cam_graph() -> None:
      if not sim.use_cuda_graph or sim.sense_graph is None:
        state["no_cam_graph"] = None
        state["captured_for_sense_graph"] = None
        return
      if state["captured_for_sense_graph"] is sim.sense_graph and state["no_cam_graph"] is not None:
        return
      with wp.ScopedDevice(sim.wp_device):
        with wp.ScopedCapture() as capture:
          _run_no_cam_kernel()
        state["no_cam_graph"] = capture.graph
        state["captured_for_sense_graph"] = sim.sense_graph

    def _selective_sense() -> None:
      cur_ctx = sim._sensor_context
      if cur_ctx is None or not _can_use_selective_depth(cur_ctx, depth_term.sensor_name):
        orig_sense()
        return

      step_counter = int(env.common_step_counter)
      # Manual sim.sense() calls without advancing step counter always run full sensing.
      if step_counter == state["last_sensed_step"]:
        orig_sense()
        return

      mode, ids = depth_term.plan_next_refresh(env)
      state["last_sensed_step"] = step_counter

      if mode == "all":
        orig_sense()
        return

      cur_ctx.prepare()
      _ensure_no_cam_graph()
      with wp.ScopedDevice(sim.wp_device):
        no_cam_graph = state["no_cam_graph"]
        if sim.use_cuda_graph and no_cam_graph is not None:
          wp.capture_launch(no_cam_graph)
        else:
          _run_no_cam_kernel()

      if mode == "partial" and ids is not None and ids.numel() > 0:
        cam = cur_ctx.camera_sensors[0]
        assert cur_ctx._depth_adr_np is not None
        render_depth_selected_worlds(
          wp_model=sim.wp_model,
          wp_data=sim.wp_data,
          rc=cur_ctx.render_context,
          mujoco_cam_id=cam.camera_idx,
          depth_adr_cam=cur_ctx._depth_adr_np[0],
          num_pixels=cam.cfg.width * cam.cfg.height,
          world_ids=ids,
          wp_device=sim.wp_device,
          ray_base=0,
        )

      cur_ctx.finalize()

    sim.sense = _selective_sense  # type: ignore[method-assign]
    sim._cref_selective_sense_installed = True  # type: ignore[attr-defined]

  return depth_term
