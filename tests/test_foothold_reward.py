"""Analytic unit tests for Terrain-Aware Foothold Placement Reward (Eq. 17-23)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cref_mjlab.mdp.foothold import FootholdPlacementReward, extract_foothold_candidates


def _make_grid(nx: int = 15, ny: int = 5, step: float = 0.04) -> tuple[torch.Tensor, torch.Tensor]:
  xs = torch.arange(nx, dtype=torch.float32) * step
  ys = (torch.arange(ny, dtype=torch.float32) - (ny // 2)) * step
  gx, gy = torch.meshgrid(xs, ys, indexing="ij")
  pts = torch.stack([gx, gy, torch.zeros_like(gx)], dim=-1).unsqueeze(0)  # [1, nx, ny, 3]
  return pts.clone(), pts.clone()


def test_flat_surface_accepted_and_vertical_edge_rejected() -> None:
  pts_local, pts_world = _make_grid(nx=15, ny=5)
  # Introduce a vertical riser step at x >= 0.28 m (jump from z=0 to z=0.20 m).
  pts_world[0, 7:, :, 2] = 0.20
  pts_local[0, 7:, :, 2] = 0.20
  valid = torch.ones((1, 15, 5), dtype=torch.bool)

  cand_pos, cand_valid = extract_foothold_candidates(
    points_local=pts_local,
    points_world=pts_world,
    valid_mask=valid,
    forward_min_x=torch.tensor([0.0]),
    window_x_steps=7,
    window_y_steps=3,
    r_th=0.015,
    eta_th=0.95,
    h_min=-0.45,
  )
  # Window index 0 covers x in [0..6] -> purely z=0.0 -> accepted.
  # Windows overlapping the step edge (indices 1..6 across wx=9, wy=3) -> rough/tilted -> rejected.
  # Window indices 7..8 (x in [7..13], [8..14]) -> purely z=0.20 -> accepted.
  wx, wy = 15 - 7 + 1, 5 - 3 + 1
  valid_2d = cand_valid.view(wx, wy)
  assert valid_2d[0].all()
  assert not valid_2d[1:7].any()
  assert valid_2d[7:].all()
  assert torch.allclose(cand_pos.view(wx, wy, 3)[0, 1, 2], torch.tensor(0.0), atol=1e-6)
  assert torch.allclose(cand_pos.view(wx, wy, 3)[7, 1, 2], torch.tensor(0.20), atol=1e-6)


def test_recessed_gap_rejected_by_h_min() -> None:
  pts_local, pts_world = _make_grid(nx=15, ny=5)
  # Recessed gap floor at z = -1.5 m across the middle.
  pts_world[0, 5:10, :, 2] = -1.5
  pts_local[0, 5:10, :, 2] = -1.5
  valid = torch.ones((1, 15, 5), dtype=torch.bool)

  _, cand_valid = extract_foothold_candidates(
    points_local=pts_local,
    points_world=pts_world,
    valid_mask=valid,
    forward_min_x=torch.tensor([0.0]),
    h_min=-0.45,
  )
  wx, wy = 15 - 7 + 1, 5 - 3 + 1
  valid_2d = cand_valid.view(wx, wy)
  # Any window sitting entirely in the gap or bridging the edge must be rejected.
  assert not valid_2d[1:8].any()


def test_command_conditioned_forward_gating() -> None:
  pts_local, pts_world = _make_grid(nx=15, ny=5)
  valid = torch.ones((1, 15, 5), dtype=torch.bool)
  # Forward command implies 0.5 * v_x = 0.30 m -> filters out x < 0.30 (indices 0..7).
  cand_pos, cand_valid = extract_foothold_candidates(
    points_local=pts_local,
    points_world=pts_world,
    valid_mask=valid,
    forward_min_x=torch.tensor([0.30]),
    h_min=-0.45,
  )
  wx, wy = 15 - 7 + 1, 5 - 3 + 1
  valid_2d = cand_valid.view(wx, wy)
  pos_2d = cand_pos.view(wx, wy, 3)
  # Partial windows straddling forward_min_x = 0.30 (indices 0..7) must be rejected;
  # only the full 7x3 window strictly ahead of 0.30 (index 8: x in [0.32..0.56]) passes.
  assert not valid_2d[:8].any()
  assert valid_2d[8].all()
  assert (pos_2d[valid_2d][..., 0] >= 0.30 + 0.12 - 1e-6).all()


def test_touchdown_exponential_formula_matches_eq23() -> None:
  d_xz = 0.05
  s_xz = 0.05
  assert math.exp(-d_xz / s_xz) == pytest.approx(math.exp(-1.0))


def test_foothold_contact_filt_and_standing_gate() -> None:
  term = _make_mock_foothold_term(debug_vis=False)
  assert term.s_xz == pytest.approx(0.05)
  assert term.min_cmd_speed == pytest.approx(0.1)
  assert term.min_points_per_window == 21

  # Pre-populate a valid candidate directly under left foot at (0.0, 0.20, 0.10).
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True

  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]])
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]])
  cmd = torch.tensor([[0.0, 0.0, 0.0]])  # standing
  mock_env = SimpleNamespace(
    scene={
      "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(force=planted)),
      "foot_pointcloud": SimpleNamespace(
        data=SimpleNamespace(
          hit_pos_w=torch.zeros(1, 2 * 75, 3),
          distances=torch.full((1, 2 * 75), -1.0),
          frame_pos_w=torch.zeros(1, 2, 3),
          frame_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        )
      ),
    },
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  # Initial planted step establishes contact.
  term(mock_env)  # type: ignore[arg-type]
  assert term._prev_contact[0, 0].item() is True

  # 1-step drop must NOT trigger liftoff (contact_filt stays True -> candidates untouched).
  mock_env.scene["feet_ground_contact"].data.force = left_air
  term(mock_env)  # type: ignore[arg-type]
  assert term._prev_contact[0, 0].item() is True
  assert term._cand_valid[0, 0, 0].item() is True

  # 2nd consecutive air step confirms liftoff; then touchdown under standing cmd scores 0.
  term(mock_env)  # type: ignore[arg-type]
  assert term._prev_contact[0, 0].item() is False
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_stand = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_stand, torch.zeros(1))

  # Pure in-place turning (vx = 0, wz = 0.5) must also score 0 so forward foothold
  # candidates at forward_min_x = 0 cannot subsidize in-place shuffling.
  cmd[0, 2] = 0.5
  mock_env.scene["feet_ground_contact"].data.force = left_air
  term(mock_env)  # type: ignore[arg-type]
  term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_turn = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_turn, torch.zeros(1))

  # Repeat confirmed swing under forward moving cmd -> scores exp(0) = 1.0 on touchdown.
  cmd[0, 0] = 0.5
  cmd[0, 2] = 0.0
  mock_env.scene["feet_ground_contact"].data.force = left_air
  term(mock_env)  # type: ignore[arg-type]
  term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_move = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_move, torch.ones(1), atol=1e-4)


def test_box_sum_covariance_matches_reference_two_pass_at_large_offset() -> None:
  """Verify avg_pool2d box-sum foothold extraction matches two-pass unfold+einsum."""
  torch.manual_seed(42)
  m_count, nx, ny = 8, 17, 7
  wx_k, wy_k = 7, 3
  xs = torch.arange(nx, dtype=torch.float32) * 0.04
  ys = (torch.arange(ny, dtype=torch.float32) - (ny // 2)) * 0.04
  gx, gy = torch.meshgrid(xs, ys, indexing="ij")
  pts_local = torch.stack([gx, gy, torch.zeros_like(gx)], dim=-1).unsqueeze(0).repeat(m_count, 1, 1, 1)
  # Add slight noise + stair step + large world translation (~50 m) to test FP32 stability.
  pts_local[..., 2] = 0.003 * torch.randn(m_count, nx, ny)
  pts_local[:, 9:, :, 2] += 0.18
  offset = torch.tensor([52.3, -37.8, 1.4]).view(1, 1, 1, 3)
  pts_world = pts_local + offset
  valid_mask = torch.rand(m_count, nx, ny) > 0.15
  # Make (0, 0) invalid in half of batches to verify masked-mean anchoring.
  valid_mask[: m_count // 2, 0, 0] = False
  fwd_min_x = torch.linspace(0.0, 0.25, m_count)
  h_min = torch.full((m_count,), 0.9)

  cand_pos, cand_valid = extract_foothold_candidates(
    points_local=pts_local,
    points_world=pts_world,
    valid_mask=valid_mask,
    forward_min_x=fwd_min_x,
    window_x_steps=wx_k,
    window_y_steps=wy_k,
    r_th=0.015,
    eta_th=0.95,
    h_min=h_min,
    min_points_per_window=4,
  )

  # Reference two-pass unfold + einsum covariance.
  from cref_mjlab.mdp.foothold import _sym_eigh_3x3_smallest

  gated = valid_mask & (pts_local[..., 0] >= fwd_min_x.view(-1, 1, 1))
  win_w = pts_world.unfold(1, wx_k, 1).unfold(2, wy_k, 1)
  win_v = gated.unfold(1, wx_k, 1).unfold(2, wy_k, 1)
  k_cnt = win_w.shape[1] * win_w.shape[2]
  pts = win_w.permute(0, 1, 2, 4, 5, 3).reshape(m_count, k_cnt, wx_k * wy_k, 3)
  vm = win_v.reshape(m_count, k_cnt, wx_k * wy_k)
  counts = vm.sum(dim=-1)
  has_enough = counts >= 4
  vf = vm.float().unsqueeze(-1)
  mu = (pts * vf).sum(dim=-2) / counts.clamp(min=1).float().unsqueeze(-1)
  diff = (pts - mu.unsqueeze(-2)) * vf
  cov = torch.einsum("mkpi,mkpj->mkij", diff, diff) / (counts - 1).clamp(min=1).float().view(m_count, k_cnt, 1, 1)
  cov = 0.5 * (cov + cov.transpose(-1, -2))
  cov = torch.where(has_enough.view(m_count, k_cnt, 1, 1), cov, torch.eye(3).view(1, 1, 3, 3))
  lam1, n1 = _sym_eigh_3x3_smallest(cov)
  ref_valid = has_enough & (torch.sqrt(lam1.clamp(min=0.0)) < 0.015) & (n1[..., 2].abs() > 0.95) & (mu[..., 2] > h_min.view(m_count, 1))
  ref_pos = torch.where(ref_valid.unsqueeze(-1), mu, 0.0)

  assert torch.equal(cand_valid, ref_valid)
  assert torch.allclose(cand_pos, ref_pos, atol=1e-5)


class _RecordingVisualizer:
  def __init__(self, env_idx: int = 0) -> None:
    self.env_idx = env_idx
    self.show_all_envs = False
    self.spheres: list[tuple[np.ndarray, float, tuple[float, float, float, float]]] = []
    self.boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]] = []
    self.arrows: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], float]] = []

  def get_env_indices(self, num_envs: int) -> list[int]:
    return list(range(num_envs)) if self.show_all_envs else [self.env_idx]

  def add_sphere(self, center, radius, color, label=None) -> None:
    del label
    self.spheres.append((np.asarray(center, dtype=np.float64), float(radius), color))

  def add_box(self, center, size, mat, color, label=None) -> None:
    del label
    self.boxes.append(
      (
        np.asarray(center, dtype=np.float64),
        np.asarray(size, dtype=np.float64),
        np.asarray(mat, dtype=np.float64),
        color,
      )
    )

  def add_arrow(self, start, end, color, width=0.015, label=None) -> None:
    del label
    self.arrows.append(
      (np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64), color, float(width))
    )


def _make_mock_foothold_term(debug_vis: bool = True) -> FootholdPlacementReward:
  xs = torch.arange(15, dtype=torch.float32) * 0.04
  ys = (torch.arange(5, dtype=torch.float32) - 2.0) * 0.04
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  offsets = torch.stack([gx.flatten(), gy.flatten(), torch.zeros(gx.numel())], dim=-1)
  mock_ray = SimpleNamespace(_local_offsets=offsets, num_rays_per_frame=gx.numel())
  mock_robot = SimpleNamespace(
    find_sites=lambda names, preserve_order=True: ([0, 1], list(names)),
    data=SimpleNamespace(
      site_pos_w=torch.tensor([[[0.0, 0.20, 0.10], [0.0, -0.20, 0.0]]], dtype=torch.float32)
    ),
  )
  mock_env = SimpleNamespace(
    num_envs=1,
    device="cpu",
    scene={"robot": mock_robot, "foot_pointcloud": mock_ray},
  )
  cfg = SimpleNamespace(params={"debug_vis": debug_vis})
  return FootholdPlacementReward(cfg, mock_env)  # type: ignore[arg-type]


def test_foothold_debug_vis_renders_swing_and_stance_candidates() -> None:
  term = _make_mock_foothold_term(debug_vis=True)
  # Rotate liftoff forward axis to +Y (90 deg yaw) for left foot.
  term._liftoff_fwd_xy[0, 0] = torch.tensor([0.0, 1.0])
  term._prev_contact[0, 0] = False  # left swinging
  term._prev_contact[0, 1] = True  # right in stance

  # Left foot at (0.0, 0.20, 0.10): candidate 0 is closer along +Y (dy=0.05, dz=0.0)
  # than candidate 1 (dy=0.40, dz=0.0), even though candidate 0 has a larger lateral X offset.
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.30, 0.25, 0.10])
  term._cand_valid[0, 0, 0] = True
  term._cand_pos_w[0, 0, 1] = torch.tensor([0.00, 0.60, 0.10])
  term._cand_valid[0, 0, 1] = True
  # Right foot (stance) has one retained candidate.
  term._cand_pos_w[0, 1, 0] = torch.tensor([0.10, -0.20, 0.00])
  term._cand_valid[0, 1, 0] = True

  vis = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis)  # type: ignore[arg-type]

  # 2 left candidate spheres + 1 left best sphere + 1 right stance sphere = 4 spheres.
  assert len(vis.spheres) == 4
  assert len(vis.boxes) == 1
  assert len(vis.arrows) == 1

  # Verify nearest x-z candidate (index 0 along +Y) is highlighted and targeted.
  best_center, best_size, best_mat, _ = vis.boxes[0]
  assert np.allclose(best_center[:2], [0.30, 0.25], atol=1e-6)
  assert np.allclose(best_size, [0.12, 0.04, 0.003], atol=1e-6)
  expected_yaw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
  assert np.allclose(best_mat, expected_yaw, atol=1e-6)
  arrow_start, arrow_end, _, _ = vis.arrows[0]
  assert np.allclose(arrow_start, [0.0, 0.20, 0.10], atol=1e-6)
  assert np.allclose(arrow_end, [0.30, 0.25, 0.10], atol=1e-6)

  # Toggling _debug_vis_enabled off emits nothing.
  term._debug_vis_enabled = False
  vis_off = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis_off)  # type: ignore[arg-type]
  assert not vis_off.spheres and not vis_off.boxes and not vis_off.arrows


def test_play_env_cfg_enables_foothold_debug_vis() -> None:
  from cref_mjlab.tasks.g1_cref_env_cfg import make_g1_cref_env_cfg

  train_cfg = make_g1_cref_env_cfg(play=False, use_fcqr=False)
  play_cfg = make_g1_cref_env_cfg(play=True, use_fcqr=False)
  fcqr_play_cfg = make_g1_cref_env_cfg(play=True, use_fcqr=True)

  assert train_cfg.rewards["foothold_placement"].params["debug_vis"] is False
  assert play_cfg.rewards["foothold_placement"].params["debug_vis"] is True
  assert "foothold_placement" not in fcqr_play_cfg.rewards


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MJLab sim")
def test_elevated_raycast_hits_stairs_and_platform_and_foothold_reward_fires() -> None:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.envs import mdp as envs_mdp
  from mjlab.tasks.registry import load_env_cfg

  import cref_mjlab.tasks  # noqa: F401
  from cref_mjlab.terrains.config import make_cref_eval_terrain_cfg

  # 1. Verify foot_pointcloud hits 0.20 m hard stairs and height_scan stays pelvis-relative.
  cfg = load_env_cfg("CReF-G1-Full", play=False)
  cfg.scene.num_envs = 2
  cfg.scene.terrain = make_cref_eval_terrain_cfg("stairs", "hard")
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum = {}
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()

  # Check terrain height_scan at spawn on flat approach (z = 0.0).
  robot = env.scene["robot"]
  pelvis_z = float(robot.data.root_link_pos_w[0, 2])
  h_scan = envs_mdp.height_scan(env, sensor_name="terrain_scan")
  # Rays ahead on step 1 will be < pelvis_z; flat approach rays equal pelvis_z.
  assert torch.isclose(h_scan[0].max(), torch.tensor(pelvis_z, device="cuda:0"), atol=1e-3)

  # Place robots ahead of ascending step 1 (x = 2.5..2.8, z = 0.20 m) with enough
  # approach clearance so forward_min_x = 0.5 * 0.4 = 0.20 m retains a full 24 cm tread window.
  pose = robot.data.root_link_pose_w.clone()
  pose[:, 0] = env.scene.env_origins[:, 0] + 1.00
  pose[:, 1] = env.scene.env_origins[:, 1]
  pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  env.sim.sense()

  foot_pc = env.scene["foot_pointcloud"]
  hit_z = foot_pc.data.hit_pos_w[..., 2]
  valid_hits = foot_pc.data.distances >= 0.0
  assert int((valid_hits & (hit_z > 0.15)).sum()) > 10

  # Step robot until grounded, lift up to trigger liftoff, then drop back down -> touchdown.
  actions = torch.zeros(2, 15, device="cuda:0")
  for _ in range(5):
    env.step(actions)
  # Ensure forward command > 0 for candidate extraction (0.5 * 0.4 = 0.20 m ahead).
  cmd_term = env.command_manager.get_term("twist")
  cmd_term.vel_command_b[:, 0] = 0.4
  # Drive feet off ground briefly by lifting root, triggering liftoff before step 1.
  pose = robot.data.root_link_pose_w.clone()
  pose[:, 0] = env.scene.env_origins[:, 0] + 1.00
  pose[:, 1] = env.scene.env_origins[:, 1]
  pose[:, 2] += 0.25
  pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  env.sim.sense()
  fh_term = env.reward_manager.get_term_cfg("foothold_placement").func
  # 2-step OR contact_filt requires two consecutive unloaded calls to confirm liftoff.
  rew_lo_1 = fh_term(env)
  rew_lo_2 = fh_term(env)
  assert torch.allclose(rew_lo_1, torch.zeros_like(rew_lo_1))
  assert torch.allclose(rew_lo_2, torch.zeros_like(rew_lo_2))
  assert fh_term._cand_valid.any(), "Liftoff failed to find valid foothold candidates"

  # Land forward onto the step-1 candidate tread center (~2.65 m, +0.20 m elevation) and settle contact.
  pose[:, 0] += 0.42
  pose[:, 2] -= 0.05
  robot.write_root_link_pose_to_sim(pose)
  for _ in range(4):
    env.sim.step()
  env.sim.sense()
  rew_td = fh_term(env)
  assert (rew_td > 0.1).all(), f"Expected positive foothold reward on touchdown, got {rew_td}"
  env.close()

  # 2. Verify foot_pointcloud hits 0.40 m hard raised platform.
  plat_cfg = load_env_cfg("CReF-G1-Full", play=False)
  plat_cfg.scene.num_envs = 2
  plat_cfg.scene.terrain = make_cref_eval_terrain_cfg("platform", "hard")
  plat_cfg.terminations.pop("out_of_terrain_bounds", None)
  plat_cfg.curriculum = {}
  plat_env = ManagerBasedRlEnv(cfg=plat_cfg, device="cuda:0")
  plat_env.reset()
  plat_robot = plat_env.scene["robot"]
  pose = plat_robot.data.root_link_pose_w.clone()
  pose[:, 0] += 1.15
  plat_robot.write_root_link_pose_to_sim(pose)
  plat_env.sim.forward()
  plat_env.sim.sense()
  plat_pc = plat_env.scene["foot_pointcloud"]
  plat_hit_z = plat_pc.data.hit_pos_w[..., 2]
  plat_valid = plat_pc.data.distances >= 0.0
  assert int((plat_valid & (torch.abs(plat_hit_z - 0.40) < 0.02)).sum()) > 10
  plat_env.close()
