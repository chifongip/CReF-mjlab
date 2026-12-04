"""Per-step cached entity kinematics invalidated automatically by sim data listeners."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from weakref import WeakKeyDictionary

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

_NEG_Z_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


class _StepKinematicsCache:
  """Per-environment cache cleared on every sim.step(), sim.forward(), or sim.reset()."""

  def __init__(self) -> None:
    self.step_values: dict[Any, torch.Tensor] = {}
    self.static_values: dict[Any, torch.Tensor] = {}
    self.global_ids: dict[Any, torch.Tensor] = {}
    self.global_id_ints: dict[Any, int] = {}

  def clear(self) -> None:
    self.step_values.clear()


_ENV_CACHE: WeakKeyDictionary[Any, _StepKinematicsCache] = WeakKeyDictionary()


def _get_cache(env: Any) -> _StepKinematicsCache | None:
  sim = getattr(env, "sim", None)
  if sim is None or not hasattr(sim, "add_data_listener"):
    return None
  try:
    cache = _ENV_CACHE.get(env)
  except TypeError:
    return None
  if cache is None:
    cache = _StepKinematicsCache()
    sim.add_data_listener(cache.clear)
    try:
      _ENV_CACHE[env] = cache
    except TypeError:
      return None
  return cache


def _has_mjlab_entity_data(asset: Any) -> bool:
  data = getattr(asset, "data", None)
  return (
    data is not None
    and hasattr(data, "indexing")
    and hasattr(data, "data")
    and hasattr(data.data, "xpos")
  )


def _normalize_id_key(ids: Sequence[int] | torch.Tensor | int) -> tuple[int, ...]:
  if isinstance(ids, int):
    return (ids,)
  if isinstance(ids, torch.Tensor):
    return tuple(int(x) for x in ids.tolist())
  return tuple(int(x) for x in ids)


def _get_global_ids(
  cache: _StepKinematicsCache,
  asset: Any,
  kind: str,
  local_ids_key: tuple[int, ...],
) -> torch.Tensor:
  key = (id(asset), kind, local_ids_key)
  gids = cache.global_ids.get(key)
  if gids is None:
    indexing = asset.data.indexing
    if kind == "body":
      src = indexing.body_ids
    elif kind == "site":
      src = indexing.site_ids
    else:
      raise ValueError(f"Unknown id kind: {kind}")
    idx = torch.tensor(local_ids_key, dtype=torch.long, device=src.device)
    gids = src[idx]
    cache.global_ids[key] = gids
  return gids


def get_neg_z_vec(device: torch.device, dtype: torch.dtype, batch_size: int) -> torch.Tensor:
  """Return cached (0, 0, -1) gravity direction expanded to [batch_size, 3]."""
  key = (device, dtype)
  vec = _NEG_Z_CACHE.get(key)
  if vec is None:
    vec = torch.tensor((0.0, 0.0, -1.0), device=device, dtype=dtype).view(1, 3)
    _NEG_Z_CACHE[key] = vec
  return vec.expand(batch_size, 3)


def get_root_pos_w(env: Any, asset: Any) -> torch.Tensor:
  """Return [B, 3] root link world position without allocating a 7D pose tensor."""
  if not _has_mjlab_entity_data(asset):
    return asset.data.root_link_pos_w
  return asset.data.data.xpos[:, asset.data.indexing.root_body_id]


def get_root_quat_w(env: Any, asset: Any) -> torch.Tensor:
  """Return [B, 4] root link world quaternion without allocating a 7D pose tensor."""
  if not _has_mjlab_entity_data(asset):
    return asset.data.root_link_quat_w
  return asset.data.data.xquat[:, asset.data.indexing.root_body_id]


def get_projected_gravity_b(env: Any, asset: Any) -> torch.Tensor:
  """Return per-step cached [B, 3] gravity vector in root body frame."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.projected_gravity_b
  key = (id(asset), "projected_gravity_b")
  val = cache.step_values.get(key)
  if val is None:
    quat_w = asset.data.data.xquat[:, asset.data.indexing.root_body_id]
    val = quat_apply_inverse(quat_w, asset.data.gravity_vec_w)
    cache.step_values[key] = val
  return val


def get_root_lin_vel_b(env: Any, asset: Any) -> torch.Tensor:
  """Return per-step cached [B, 3] root link linear velocity in root body frame."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.root_link_lin_vel_b
  key = (id(asset), "root_lin_vel_b")
  val = cache.step_values.get(key)
  if val is None:
    root_id = asset.data.indexing.root_body_id
    sim_data = asset.data.data
    pos = sim_data.xpos[:, root_id]
    subtree_com = sim_data.subtree_com[:, root_id]
    cvel = sim_data.cvel[:, root_id]
    lin_vel_w = cvel[:, 3:6] - torch.cross(cvel[:, 0:3], subtree_com - pos, dim=-1)
    quat_w = sim_data.xquat[:, root_id]
    val = quat_apply_inverse(quat_w, lin_vel_w)
    cache.step_values[key] = val
  return val


def get_root_ang_vel_b(env: Any, asset: Any) -> torch.Tensor:
  """Return per-step cached [B, 3] root link angular velocity in root body frame."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.root_link_ang_vel_b
  key = (id(asset), "root_ang_vel_b")
  val = cache.step_values.get(key)
  if val is None:
    root_id = asset.data.indexing.root_body_id
    sim_data = asset.data.data
    ang_vel_w = sim_data.cvel[:, root_id, 0:3]
    quat_w = sim_data.xquat[:, root_id]
    val = quat_apply_inverse(quat_w, ang_vel_w)
    cache.step_values[key] = val
  return val


def get_body_pos_w(
  env: Any, asset: Any, body_ids: Sequence[int] | torch.Tensor, key_tuple: tuple[int, ...] | None = None
) -> torch.Tensor:
  """Return per-step cached [B, K, 3] world positions for ONLY the requested body IDs."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.body_link_pos_w[:, body_ids]
  id_key = key_tuple if key_tuple is not None else _normalize_id_key(body_ids)
  ckey = (id(asset), "body_pos_w", id_key)
  val = cache.step_values.get(ckey)
  if val is None:
    gids = _get_global_ids(cache, asset, "body", id_key)
    val = asset.data.data.xpos[:, gids]
    cache.step_values[ckey] = val
  return val


def _get_global_id_int(
  cache: _StepKinematicsCache,
  asset: Any,
  kind: str,
  local_id: int,
) -> int:
  key = (id(asset), kind, local_id)
  gid = cache.global_id_ints.get(key)
  if gid is None:
    indexing = asset.data.indexing
    src = indexing.body_ids if kind == "body" else indexing.site_ids
    gid = int(src[local_id].item())
    cache.global_id_ints[key] = gid
  return gid


def get_single_body_quat_w(env: Any, asset: Any, body_id: int) -> torch.Tensor:
  """Return [B, 4] world quaternion for a single body without 34-body pose concatenation."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.body_link_quat_w[:, body_id]
  gid = _get_global_id_int(cache, asset, "body", body_id)
  return asset.data.data.xquat[:, gid]


def get_single_body_ang_vel_w(env: Any, asset: Any, body_id: int) -> torch.Tensor:
  """Return [B, 3] world angular velocity for a single body directly from cvel."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.body_link_ang_vel_w[:, body_id]
  gid = _get_global_id_int(cache, asset, "body", body_id)
  return asset.data.data.cvel[:, gid, 0:3]


def get_body_lin_vel_w(
  env: Any, asset: Any, body_ids: Sequence[int] | torch.Tensor, key_tuple: tuple[int, ...] | None = None
) -> torch.Tensor:
  """Return per-step cached [B, K, 3] world linear velocities for ONLY the requested bodies."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.body_link_lin_vel_w[:, body_ids]
  id_key = key_tuple if key_tuple is not None else _normalize_id_key(body_ids)
  ckey = (id(asset), "body_lin_vel_w", id_key)
  val = cache.step_values.get(ckey)
  if val is None:
    gids = _get_global_ids(cache, asset, "body", id_key)
    sim_data = asset.data.data
    root_id = asset.data.indexing.root_body_id
    pos = sim_data.xpos[:, gids]  # [B, K, 3]
    subtree_com = sim_data.subtree_com[:, root_id].unsqueeze(1)  # [B, 1, 3]
    cvel = sim_data.cvel[:, gids]  # [B, K, 6]
    val = cvel[..., 3:6] - torch.cross(cvel[..., 0:3], subtree_com - pos, dim=-1)
    cache.step_values[ckey] = val
  return val


def get_site_pos_w(
  env: Any, asset: Any, site_ids: Sequence[int] | torch.Tensor, key_tuple: tuple[int, ...] | None = None
) -> torch.Tensor:
  """Return [B, K, 3] world site positions directly from site_xpos (zero quat_from_matrix)."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.site_pos_w[:, site_ids]
  id_key = key_tuple if key_tuple is not None else _normalize_id_key(site_ids)
  ckey = (id(asset), "site_pos_w", id_key)
  val = cache.step_values.get(ckey)
  if val is None:
    gids = _get_global_ids(cache, asset, "site", id_key)
    val = asset.data.data.site_xpos[:, gids]
    cache.step_values[ckey] = val
  return val


def get_soft_joint_pos_limits(
  env: Any, asset: Any, jnt_ids: Sequence[int] | slice
) -> torch.Tensor:
  """Return cached soft joint position limits [B, J, 2] (static unless jnt_range DR active)."""
  cache = _get_cache(env)
  if cache is None or not _has_mjlab_entity_data(asset):
    return asset.data.soft_joint_pos_limits[:, jnt_ids]
  id_key = "all" if isinstance(jnt_ids, slice) else _normalize_id_key(jnt_ids)
  ckey = (id(asset), "soft_joint_pos_limits", id_key)
  expanded = getattr(env.sim, "expanded_fields", ())
  if "jnt_range" not in expanded:
    val = cache.static_values.get(ckey)
    if val is None:
      val = asset.data.soft_joint_pos_limits[:, jnt_ids].contiguous()
      cache.static_values[ckey] = val
    return val
  val = cache.step_values.get(ckey)
  if val is None:
    val = asset.data.soft_joint_pos_limits[:, jnt_ids]
    cache.step_values[ckey] = val
  return val
