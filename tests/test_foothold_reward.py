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
  # Center-based gating at forward_min_x = 0.30 m: window index i has center 0.04*(i+3),
  # so indices 0..4 (centers 0.12..0.28 m) are rejected and 5..8 (centers 0.32..0.44 m) pass.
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
  assert not valid_2d[:5].any()
  assert valid_2d[5:].all()
  assert (pos_2d[valid_2d][..., 0] >= 0.30 - 1e-6).all()


def test_touchdown_exponential_formula_matches_eq23() -> None:
  d_xz = 0.05
  s_xz = 0.05
  assert math.exp(-d_xz / s_xz) == pytest.approx(math.exp(-1.0))


def test_foothold_contact_filt_and_standing_gate() -> None:
  term = _make_mock_foothold_term(debug_vis=False)
  assert term.s_xz == pytest.approx(0.04)
  assert term.min_cmd_speed == pytest.approx(0.1)
  assert term.min_air_time_s == pytest.approx(0.20)
  assert term.forward_margin_max == pytest.approx(0.15)
  assert term.min_points_per_window == 21
  assert term.recess_margin == pytest.approx(0.55)
  assert term.forward_eps == pytest.approx(1e-4)

  # Pre-populate a valid candidate directly under left foot at (0.0, 0.20, 0.10).
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True

  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]])
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]])
  cmd = torch.tensor([[0.0, 0.0, 0.0]])  # standing
  mock_env = SimpleNamespace(
    step_dt=0.02,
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

  # Short micro-shuffle swing (2 air steps = 0.04 s < min_air_time_s=0.25 s) under forward
  # moving cmd must score 0 so rapid shuffling cannot farm foothold reward.
  cmd[0, 0] = 0.5
  cmd[0, 2] = 0.0
  mock_env.scene["feet_ground_contact"].data.force = left_air
  term(mock_env)  # type: ignore[arg-type]
  term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_short = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_short, torch.zeros(1))

  # Full swing on left foot (11 air steps = 0.22 s >= 0.20 s) under forward moving cmd ->
  # dt-compensated exp(0) / 0.02 = 50.0 on touchdown.
  mock_env.scene["feet_ground_contact"].data.force = left_air
  for _ in range(11):
    term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_move = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_move, torch.tensor([1.0 / 0.02]), atol=5e-3)

  # Repeated same-foot (left) swing without opposite foot alternating -> blocked (0.0)
  # so a one-leg scooter/skating gait cannot farm foothold reward.
  mock_env.scene["feet_ground_contact"].data.force = left_air
  for _ in range(11):
    term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.0, 0.20, 0.10])
  term._cand_valid[0, 0, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_repeat = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_repeat, torch.zeros(1))

  # Short micro-tap on right foot (< 0.20 s) must NOT unlock left foot.
  right_air = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, 0.0]]])
  mock_env.scene["feet_ground_contact"].data.force = right_air
  term(mock_env)  # type: ignore[arg-type]
  term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 1, 0] = torch.tensor([0.0, -0.20, 0.0])
  term._cand_valid[0, 1, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  assert torch.allclose(term(mock_env), torch.zeros(1))
  assert term._last_td_foot[0].item() == 0

  # Full swing on opposite (right) foot (>= 0.20 s) alternates and scores full 1.0 / 0.02.
  mock_env.scene["feet_ground_contact"].data.force = right_air
  for _ in range(11):
    term(mock_env)  # type: ignore[arg-type]
  term._cand_pos_w[0, 1, 0] = torch.tensor([0.0, -0.20, 0.0])
  term._cand_valid[0, 1, 0] = True
  mock_env.scene["feet_ground_contact"].data.force = planted
  rew_alt = term(mock_env)  # type: ignore[arg-type]
  assert torch.allclose(rew_alt, torch.tensor([1.0 / 0.02]), atol=5e-3)
  assert term._last_td_foot[0].item() == 1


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

  # Reference two-pass unfold + einsum covariance with center-based forward gating.
  from cref_mjlab.mdp.foothold import _sym_eigh_3x3_smallest

  win_w = pts_world.unfold(1, wx_k, 1).unfold(2, wy_k, 1)
  win_lx = pts_local[..., 0].unfold(1, wx_k, 1).unfold(2, wy_k, 1)
  win_v = valid_mask.unfold(1, wx_k, 1).unfold(2, wy_k, 1)
  k_cnt = win_w.shape[1] * win_w.shape[2]
  pts = win_w.permute(0, 1, 2, 4, 5, 3).reshape(m_count, k_cnt, wx_k * wy_k, 3)
  lx = win_lx.reshape(m_count, k_cnt, wx_k * wy_k)
  vm = win_v.reshape(m_count, k_cnt, wx_k * wy_k)
  counts = vm.sum(dim=-1)
  has_enough = counts >= 4
  vf = vm.float().unsqueeze(-1)
  mu = (pts * vf).sum(dim=-2) / counts.clamp(min=1).float().unsqueeze(-1)
  mu_lx = (lx * vm.float()).sum(dim=-1) / counts.clamp(min=1).float()
  diff = (pts - mu.unsqueeze(-2)) * vf
  cov = torch.einsum("mkpi,mkpj->mkij", diff, diff) / (counts - 1).clamp(min=1).float().view(m_count, k_cnt, 1, 1)
  cov = 0.5 * (cov + cov.transpose(-1, -2))
  cov = torch.where(has_enough.view(m_count, k_cnt, 1, 1), cov, torch.eye(3).view(1, 1, 3, 3))
  lam1, n1 = _sym_eigh_3x3_smallest(cov)
  ref_valid = (
    has_enough
    & (mu_lx >= (fwd_min_x.view(m_count, 1) - 1e-4))
    & (torch.sqrt(lam1.clamp(min=0.0)) < 0.015)
    & (n1[..., 2].abs() > 0.95)
    & (mu[..., 2] > h_min.view(m_count, 1))
  )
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


def test_foothold_debug_vis_renders_last_10_selected_and_actual_placements() -> None:
  term = _make_mock_foothold_term(debug_vis=True)
  assert term.vis_history_len == 10

  planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]])
  left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, -200.0]]])
  right_air = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, 0.0]]])
  both_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
  cmd = torch.tensor([[0.5, 0.0, 0.0]])

  # Build a flat horizontal ray hit grid so liftoff extracts valid candidates.
  xs = torch.arange(15, dtype=torch.float32) * 0.04
  ys = (torch.arange(5, dtype=torch.float32) - 2.0) * 0.04
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  pts = torch.stack([gx.flatten(), gy.flatten(), torch.zeros(gx.numel())], dim=-1)
  mock_env = SimpleNamespace(
    step_dt=0.02,
    scene={
      "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(force=planted)),
      "foot_pointcloud": SimpleNamespace(
        data=SimpleNamespace(
          hit_pos_w=pts.unsqueeze(0).repeat(1, 2, 1),
          distances=torch.ones(1, 2 * gx.numel()),
          frame_pos_w=torch.zeros(1, 2, 3),
          frame_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
        )
      ),
    },
    command_manager=SimpleNamespace(get_command=lambda name: cmd),
  )

  # Initial spawn contact without prior liftoff has no candidates -> nothing recorded.
  term(mock_env)  # type: ignore[arg-type]
  vis_empty = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis_empty)  # type: ignore[arg-type]
  assert not vis_empty.spheres and not vis_empty.boxes and not vis_empty.arrows

  # During swing (before touchdown), all valid liftoff candidates are drawn as uniform
  # yellow spheres without any live swing preview highlight, boxes, or arrows.
  mock_env.scene["feet_ground_contact"].data.force = left_air
  term(mock_env)  # type: ignore[arg-type]
  term(mock_env)  # type: ignore[arg-type]
  assert term._prev_contact[0, 0].item() is False
  term._liftoff_fwd_xy[0, 0] = torch.tensor([0.0, 1.0])
  term._cand_valid[0, 0] = False
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.30, 0.25, 0.10])
  term._cand_valid[0, 0, 0] = True
  term._cand_pos_w[0, 0, 1] = torch.tensor([0.00, 0.60, 0.10])
  term._cand_valid[0, 0, 1] = True
  term.robot.data.site_pos_w[0, 0] = torch.tensor([0.0, 0.20, 0.10])
  vis_swing = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis_swing)  # type: ignore[arg-type]
  assert len(vis_swing.spheres) == 2
  assert not vis_swing.boxes and not vis_swing.arrows
  assert vis_swing.spheres[0][1] == pytest.approx(0.009)
  assert vis_swing.spheres[1][1] == pytest.approx(0.009)
  assert vis_swing.spheres[0][2] == vis_swing.spheres[1][2] == (0.95, 0.85, 0.20, 0.60)

  # Complete 12 touchdowns alternating feet + a simultaneous dual-foot touchdown:
  # First, land the active left swing set up above.
  mock_env.scene["feet_ground_contact"].data.force = planted
  term(mock_env)  # step #1 recorded

  # Record 11 more touchdowns (steps #2..#12), ending with a simultaneous both-foot touchdown.
  for step_idx in range(2, 11):
    foot = step_idx % 2
    mock_env.scene["feet_ground_contact"].data.force = left_air if foot == 0 else right_air
    term(mock_env)  # type: ignore[arg-type]
    term(mock_env)  # type: ignore[arg-type]
    term._cand_valid[0, foot] = False
    term._cand_pos_w[0, foot, 0] = torch.tensor([float(step_idx), 0.20 if foot == 0 else -0.20, 0.0])
    term._cand_valid[0, foot, 0] = True
    term.robot.data.site_pos_w[0, foot] = torch.tensor(
      [float(step_idx) + 0.05, 0.20 if foot == 0 else -0.20, 0.0]
    )
    mock_env.scene["feet_ground_contact"].data.force = planted
    term(mock_env)  # type: ignore[arg-type]

  # Steps #11 and #12: simultaneous both-foot liftoff & touchdown in the same step.
  mock_env.scene["feet_ground_contact"].data.force = both_air
  term(mock_env)  # type: ignore[arg-type]
  term(mock_env)  # type: ignore[arg-type]
  term._cand_valid[0] = False
  term._cand_pos_w[0, 0, 0] = torch.tensor([11.0, 0.20, 0.0])
  term._cand_valid[0, 0, 0] = True
  term._cand_pos_w[0, 1, 0] = torch.tensor([12.0, -0.20, 0.0])
  term._cand_valid[0, 1, 0] = True
  term.robot.data.site_pos_w[0, 0] = torch.tensor([11.05, 0.20, 0.0])
  term.robot.data.site_pos_w[0, 1] = torch.tensor([12.05, -0.20, 0.0])
  mock_env.scene["feet_ground_contact"].data.force = planted
  term(mock_env)  # type: ignore[arg-type]

  vis = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis)  # type: ignore[arg-type]

  # Retained current valid candidates (2 stance spheres: left=11.0, right=12.0) PLUS
  # last 10 touchdowns: 2 + 10 * (1 cand sphere + 1 actual sphere) = 22 spheres,
  # and no boxes or arrows.
  n_current_cands = int(term._cand_valid[0].sum().item())
  assert n_current_cands == 2
  assert len(vis.spheres) == n_current_cands + 20
  assert not vis.boxes
  assert not vis.arrows

  # Steps #1 and #2 were evicted; oldest retained is step #3 (x = 3.0), newest are #11 and #12.
  hist_spheres = vis.spheres[n_current_cands:]
  cand_xs = [float(s[0][0]) for s in hist_spheres[0::2]]
  actual_xs = [float(s[0][0]) for s in hist_spheres[1::2]]
  assert cand_xs == pytest.approx([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
  assert actual_xs == pytest.approx([3.05, 4.05, 5.05, 6.05, 7.05, 8.05, 9.05, 10.05, 11.05, 12.05])

  # Verify lateral tie-breaking picks the candidate laterally closest to the foot
  # at touchdown without changing d_xz, and no live swing preview is rendered beforehand.
  term.reset()
  term._prev_contact[0, 0] = False
  term._liftoff_fwd_xy[0, 0] = torch.tensor([1.0, 0.0])
  term._cand_pos_w[0, 0, 0] = torch.tensor([0.30, 0.10, 0.0])  # dy = -0.10
  term._cand_pos_w[0, 0, 1] = torch.tensor([0.30, 0.20, 0.0])  # dy = 0.00 (laterally aligned)
  term._cand_pos_w[0, 0, 2] = torch.tensor([0.30, 0.30, 0.0])  # dy = +0.10
  term._cand_valid[0, 0, :3] = True
  term.robot.data.site_pos_w[0, 0] = torch.tensor([0.30, 0.20, 0.05])
  vis_tie = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis_tie)  # type: ignore[arg-type]
  assert len(vis_tie.spheres) == 3
  assert all(s[1] == pytest.approx(0.009) for s in vis_tie.spheres)
  mock_env.scene["feet_ground_contact"].data.force = planted
  term.robot.data.site_pos_w[0, 0] = torch.tensor([0.30, 0.20, 0.00])
  term(mock_env)  # type: ignore[arg-type]
  assert np.allclose(term._vis_hist_cand_pos[0, 0].numpy(), [0.30, 0.20, 0.0], atol=1e-6)

  # Verify reset clears history and toggling _debug_vis_enabled off emits nothing.
  term.reset()
  vis_reset = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis_reset)  # type: ignore[arg-type]
  assert not vis_reset.spheres and not vis_reset.boxes and not vis_reset.arrows

  term._vis_hist_cand_pos[0, 0] = torch.tensor([0.30, 0.25, 0.10])
  term._vis_hist_actual_pos[0, 0] = torch.tensor([0.00, 0.20, 0.10])
  term._vis_hist_foot_idx[0, 0] = 0
  term._vis_hist_valid[0, 0] = True
  term._vis_hist_count[0] = 1
  term._debug_vis_enabled = False
  vis_off = _RecordingVisualizer(env_idx=0)
  term.debug_vis(vis_off)  # type: ignore[arg-type]
  assert not vis_off.spheres and not vis_off.boxes and not vis_off.arrows


def test_forward_gating_float32_boundary_tolerance() -> None:
  """Verify float32 grid/rotation rounding does not drop exact forward_min_x columns."""
  size_x, size_y, res, offset_x = 1.68, 0.24, 0.04, 0.76
  xs = torch.arange(-size_x / 2, size_x / 2 + res * 0.5, res, dtype=torch.float32) + offset_x
  ys = torch.arange(-size_y / 2, size_y / 2 + res * 0.5, res, dtype=torch.float32)
  # Confirm raw float32 grid arithmetic drops xs[7] slightly below exact 0.20 m.
  assert xs[7].item() < 0.20
  gx, gy = torch.meshgrid(xs, ys, indexing="ij")
  pts = torch.stack([gx, gy, torch.zeros_like(gx)], dim=-1).unsqueeze(0)
  # Also simulate ~1e-5 m world-frame subtraction/rotation jitter on every X ray.
  pts_jittered = pts.clone()
  pts_jittered[..., 0] -= 1e-5
  valid = torch.ones((1, xs.numel(), ys.numel()), dtype=torch.bool)

  for test_pts in (pts, pts_jittered):
    for fwd_min, expected_min_cx in ((0.20, 0.20), (0.40, 0.40)):
      cand_pos, cand_valid = extract_foothold_candidates(
        points_local=test_pts,
        points_world=test_pts,
        valid_mask=valid,
        forward_min_x=torch.tensor([fwd_min], dtype=torch.float32),
      )
      accepted_x = cand_pos[cand_valid][..., 0]
      assert accepted_x.numel() > 0
      assert accepted_x.min().item() == pytest.approx(expected_min_cx, abs=1e-4)
      assert accepted_x.max().item() == pytest.approx(1.48, abs=1e-4)

  # Confirm zero tolerance drops the exact 0.20 m center under float32 jitter (regression guard).
  cand_pos_zero, cand_valid_zero = extract_foothold_candidates(
    points_local=pts_jittered,
    points_world=pts_jittered,
    valid_mask=valid,
    forward_min_x=torch.tensor([0.20], dtype=torch.float32),
    forward_eps=0.0,
  )
  assert cand_pos_zero[cand_valid_zero][..., 0].min().item() == pytest.approx(0.24, abs=1e-4)


def test_large_gap_far_landing_visibility_and_fcqr_near_foot_unchanged() -> None:
  """Verify extended 43x7 grid sees far landings across 0.75/0.80 m gaps without altering FCQR."""
  res = 0.04
  xs_new = torch.arange(-0.84, 0.84 + res * 0.5, res, dtype=torch.float32) + 0.76
  xs_old = torch.arange(-0.56, 0.56 + res * 0.5, res, dtype=torch.float32) + 0.48
  ys = torch.arange(-0.12, 0.12 + res * 0.5, res, dtype=torch.float32)
  assert xs_new.numel() == 43
  assert xs_new[0].item() == pytest.approx(-0.08, abs=1e-5)
  assert xs_new[-1].item() == pytest.approx(1.60, abs=1e-5)

  # Near-foot rays within FCQR foot_radius=0.12 m (+ 1e-4 float32 tol) must match the original grid.
  gx_n, gy_n = torch.meshgrid(xs_new, ys, indexing="xy")
  gx_o, gy_o = torch.meshgrid(xs_old, ys, indexing="xy")
  off_n = torch.stack([gx_n.flatten(), gy_n.flatten()], dim=-1)
  off_o = torch.stack([gx_o.flatten(), gy_o.flatten()], dim=-1)
  near_n = off_n[torch.linalg.norm(off_n, dim=-1) <= 0.12 + 1e-4]
  near_o = off_o[torch.linalg.norm(off_o, dim=-1) <= 0.12 + 1e-4]
  assert near_n.shape == near_o.shape == (28, 2)
  assert torch.allclose(near_n, near_o, atol=1e-5)

  gx, gy = torch.meshgrid(xs_new, ys, indexing="ij")
  valid = torch.ones((1, xs_new.numel(), ys.numel()), dtype=torch.bool)
  fwd_min = torch.tensor([0.30], dtype=torch.float32)  # v_x = 0.6 m/s

  # Hard (0.75 m) and OOD (0.80 m) gaps must expose far-side candidates from typical trailing-foot
  # liftoff distances (d_edge = 0.35..0.55 m), with zero total-candidate dead zone on 0.75 m gap.
  for gap_w, d_edge in ((0.75, 0.40), (0.75, 0.55), (0.80, 0.45)):
    gz = torch.where((gx > d_edge) & (gx < d_edge + gap_w), -1.5, 0.0)
    pts = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)
    cand_pos, cand_valid = extract_foothold_candidates(
      points_local=pts, points_world=pts, valid_mask=valid, forward_min_x=fwd_min
    )
    far_x = cand_pos[cand_valid][..., 0]
    assert bool((far_x > d_edge + gap_w).any()), (
      f"Expected far-landing candidates for gap={gap_w} m at d_edge={d_edge} m"
    )

  for de_cm in range(0, 81, 2):
    d_edge = de_cm / 100.0
    gz = torch.where((gx > d_edge) & (gx < d_edge + 0.75), -1.5, 0.0)
    pts = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)
    _, cand_valid = extract_foothold_candidates(
      points_local=pts, points_world=pts, valid_mask=valid, forward_min_x=fwd_min
    )
    assert bool(cand_valid.any()), f"Zero-candidate dead zone on 0.75 m gap at d_edge={d_edge} m"


def test_recess_margin_accepts_descents_and_rejects_plunge_and_pit() -> None:
  """Verify recess_margin=0.55 handles +6 cm liftoff rise on hard/OOD descents while blocking -0.60/-1.50 m."""
  pts_local, pts_world = _make_grid(nx=15, ny=5)
  valid = torch.ones((1, 15, 5), dtype=torch.bool)
  h_min = 0.06 - 0.55  # z_foot_liftoff = +0.06 m above departed step/platform

  for target_z, should_accept in (
    (-0.40, True),   # Hard 0.20 m stair step +2 or 0.40 m platform floor
    (-0.43, True),   # OOD 0.43 m platform floor
    (-0.46, True),   # OOD 0.23 m stair step +2
    (-0.60, False),  # Hard 0.20 m stair step +3 (3-step plunge)
    (-1.50, False),  # Recessed gap pit floor
  ):
    pts_w = pts_world.clone()
    pts_w[..., 2] = target_z
    _, cand_valid = extract_foothold_candidates(
      points_local=pts_local,
      points_world=pts_w,
      valid_mask=valid,
      forward_min_x=torch.tensor([0.0]),
      h_min=h_min,
    )
    assert bool(cand_valid.any()) is should_accept, (
      f"Expected accept={should_accept} for target_z={target_z} with h_min={h_min}"
    )


def test_play_env_cfg_enables_foothold_debug_vis() -> None:
  from cref_mjlab.tasks.g1_cref_env_cfg import make_g1_cref_env_cfg

  train_cfg = make_g1_cref_env_cfg(play=False, use_fcqr=False)
  play_cfg = make_g1_cref_env_cfg(play=True, use_fcqr=False)
  fcqr_play_cfg = make_g1_cref_env_cfg(play=True, use_fcqr=True)

  assert train_cfg.rewards["foothold_placement"].params["debug_vis"] is False
  assert train_cfg.rewards["foothold_placement"].params["recess_margin"] == pytest.approx(0.55)
  assert play_cfg.rewards["foothold_placement"].params["debug_vis"] is True
  assert "foothold_placement" not in fcqr_play_cfg.rewards

  foot_pc_cfg = next(s for s in train_cfg.scene.sensors if s.name == "foot_pointcloud")
  assert foot_pc_cfg.pattern.size == (1.68, 0.24)
  assert foot_pc_cfg.pattern.offset == (0.76, 0.0)
  assert foot_pc_cfg.pattern.z_offset == pytest.approx(1.5)


def test_stance_aware_gating_on_stairs_gap_takeoff_and_flight() -> None:
  """Verify stance-aware center gating across stairs (both-on-k & alternating), gap takeoff, and flight."""
  res = 0.04
  xs = torch.arange(-0.84, 0.84 + res * 0.5, res, dtype=torch.float32) + 0.76  # [-0.08..1.60], 43
  ys = torch.arange(-0.12, 0.12 + res * 0.5, res, dtype=torch.float32)  # [-0.12..0.12], 7
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  offsets = torch.stack([gx.flatten(), gy.flatten(), torch.zeros(gx.numel())], dim=-1)
  n_rays = gx.numel()

  def _run_liftoff(
    left_pos: tuple[float, float, float],
    right_pos: tuple[float, float, float],
    z_fn,
    vx_cmd: float,
    other_in_contact: bool = True,
  ) -> torch.Tensor:
    mock_ray = SimpleNamespace(_local_offsets=offsets, num_rays_per_frame=n_rays)
    site_pos = torch.tensor([[list(left_pos), list(right_pos)]], dtype=torch.float32)
    mock_robot = SimpleNamespace(
      find_sites=lambda names, preserve_order=True: ([0, 1], list(names)),
      data=SimpleNamespace(site_pos_w=site_pos),
    )
    init_env = SimpleNamespace(
      num_envs=1, device="cpu", scene={"robot": mock_robot, "foot_pointcloud": mock_ray}
    )
    term = FootholdPlacementReward(SimpleNamespace(params={"debug_vis": False}), init_env)  # type: ignore[arg-type]

    # Build world hits for left foot (lifting) and right foot (stance).
    left_wx = offsets[:, 0] + left_pos[0]
    left_wy = offsets[:, 1] + left_pos[1]
    left_wz = z_fn(left_wx)
    left_hits = torch.stack([left_wx, left_wy, left_wz], dim=-1)
    right_wx = offsets[:, 0] + right_pos[0]
    right_wy = offsets[:, 1] + right_pos[1]
    right_wz = z_fn(right_wx)
    right_hits = torch.stack([right_wx, right_wy, right_wz], dim=-1)
    hits = torch.cat([left_hits, right_hits], dim=0).unsqueeze(0)

    planted = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, -200.0]]])
    right_fz = -200.0 if other_in_contact else 0.0
    left_air = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, right_fz]]])
    cmd = torch.tensor([[vx_cmd, 0.0, 0.0]])
    env = SimpleNamespace(
      step_dt=0.02,
      scene={
        "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(force=planted)),
        "foot_pointcloud": SimpleNamespace(
          data=SimpleNamespace(
            hit_pos_w=hits,
            distances=torch.ones(1, 2 * n_rays),
            frame_pos_w=site_pos,
            frame_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
          )
        ),
      },
      command_manager=SimpleNamespace(get_command=lambda name: cmd),
    )
    # 1 planted step -> 2 air steps to pass 2-step OR contact_filt and trigger liftoff.
    term(env)  # type: ignore[arg-type]
    env.scene["feet_ground_contact"].data.force = left_air
    term(env)  # type: ignore[arg-type]
    term(env)  # type: ignore[arg-type]
    valid = term._cand_valid[0, 0]
    return term._cand_pos_w[0, 0][valid]

  # 30 cm stair treads with 20 cm risers: Step k centered at x = 0.30 * k (spanning [0.30*k - 0.15, 0.30*k + 0.15]).
  def stair_z(wx: torch.Tensor) -> torch.Tensor:
    step_idx = torch.floor((wx + 0.15) / 0.30)
    return 0.20 * step_idx

  # Case 1: Both feet centered on Step 0 (x=0.0). At all obstacle speeds 0.4..1.0 m/s,
  # Step 0 must be excluded and Step 1 (x=0.30, z=0.20) must ALWAYS have valid candidates.
  for vx in (0.4, 0.6, 0.8, 1.0):
    cands = _run_liftoff((0.0, 0.12, 0.0), (0.0, -0.12, 0.0), stair_z, vx_cmd=vx)
    assert cands.shape[0] > 0
    assert not bool((cands[:, 0] < 0.15).any()), f"Step k leaked at vx={vx}"
    step1_mask = (cands[:, 0] > 0.15) & (cands[:, 0] < 0.45) & (torch.abs(cands[:, 2] - 0.20) < 1e-4)
    assert bool(step1_mask.any()), f"Step k+1 skipped at vx={vx}"

  # Case 2: Alternating stride — lifting foot on Step -1 (x=-0.30, z=-0.20), stance foot on Step 0 (x=0.0, z=0.0).
  # At all obstacle speeds 0.4..1.0 m/s, Step 0 (x=0.0) must be EXCLUDED and Step 1 (x=0.30, z=0.20) SELECTED.
  for vx in (0.4, 0.6, 0.8, 1.0):
    cands = _run_liftoff((-0.30, 0.12, -0.20), (0.0, -0.12, 0.0), stair_z, vx_cmd=vx)
    assert cands.shape[0] > 0
    step0_mask = (cands[:, 0] > -0.15) & (cands[:, 0] < 0.15)
    assert not bool(step0_mask.any()), f"Stance Step k leaked during alternating stride at vx={vx}"
    step1_mask = (cands[:, 0] > 0.15) & (cands[:, 0] < 0.45) & (torch.abs(cands[:, 2] - 0.20) < 1e-4)
    assert bool(step1_mask.any()), f"Step k+1 missing during alternating stride at vx={vx}"

  # Case 3: Gap takeoff setup step — stance foot at x=0.25, 0.75 m gap in [0.60, 1.35] m, vx=1.0 m/s.
  # Both a pre-gap setup foothold near x=0.48 and far-side landings (x > 1.35) must remain valid.
  def gap_z(wx: torch.Tensor) -> torch.Tensor:
    return torch.where((wx > 0.60) & (wx < 1.35), torch.full_like(wx, -1.5), torch.zeros_like(wx))

  cands_gap = _run_liftoff((0.0, 0.12, 0.0), (0.25, -0.12, 0.0), gap_z, vx_cmd=1.0)
  assert bool(((cands_gap[:, 0] >= 0.45) & (cands_gap[:, 0] <= 0.50)).any()), "Gap takeoff setup step missing"
  assert bool((cands_gap[:, 0] > 1.35).any()), "Far-side gap landing missing"

  # Case 4: Flight fallback — other foot ahead at x=0.30 but NOT in contact -> x_base falls back to 0.0.
  cands_flight = _run_liftoff((0.0, 0.12, 0.0), (0.30, -0.12, 0.0), lambda wx: torch.zeros_like(wx), vx_cmd=0.6, other_in_contact=False)
  assert cands_flight[:, 0].min().item() == pytest.approx(0.16, abs=1e-4)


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
  cfg.terminations.pop("heading_deviation", None)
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
  # 2-step OR contact_filt requires two consecutive unloaded calls to confirm liftoff;
  # hold in air for 13 total steps (0.26 s >= min_air_time_s=0.25 s) before landing.
  rew_lo_1 = fh_term(env)
  rew_lo_2 = fh_term(env)
  assert torch.allclose(rew_lo_1, torch.zeros_like(rew_lo_1))
  assert torch.allclose(rew_lo_2, torch.zeros_like(rew_lo_2))
  assert fh_term._cand_valid.any(), "Liftoff failed to find valid foothold candidates"
  for _ in range(11):
    assert torch.allclose(fh_term(env), torch.zeros_like(rew_lo_1))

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

  # 3. Verify extended foot_pointcloud finds far-side foothold candidates across a 0.75 m hard gap.
  gap_cfg = load_env_cfg("CReF-G1-Full", play=False)
  gap_cfg.scene.num_envs = 2
  gap_cfg.scene.terrain = make_cref_eval_terrain_cfg("gap", "hard")
  gap_cfg.terminations.pop("out_of_terrain_bounds", None)
  gap_cfg.curriculum = {}
  gap_env = ManagerBasedRlEnv(cfg=gap_cfg, device="cuda:0")
  gap_env.reset()
  gap_robot = gap_env.scene["robot"]
  gap_actions = torch.zeros(2, 15, device="cuda:0")
  for _ in range(5):
    gap_env.step(gap_actions)
  # Gap spans local x in [2.50, 3.25] (spawn_x=1.20 -> env_origin + [1.30, 2.05]).
  # Place robot ~0.35 m behind the gap edge and confirm liftoff at vx=0.6 m/s.
  gap_cmd = gap_env.command_manager.get_term("twist")
  gap_cmd.vel_command_b[:, 0] = 0.6
  gap_pose = gap_robot.data.root_link_pose_w.clone()
  gap_pose[:, 0] = gap_env.scene.env_origins[:, 0] + 0.90
  gap_pose[:, 1] = gap_env.scene.env_origins[:, 1]
  gap_pose[:, 2] += 0.15
  gap_pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
  gap_robot.write_root_link_pose_to_sim(gap_pose)
  gap_env.sim.forward()
  gap_env.sim.sense()
  gap_fh = gap_env.reward_manager.get_term_cfg("foothold_placement").func
  gap_fh(gap_env)
  gap_fh(gap_env)
  far_edge_x = gap_env.scene.env_origins[:, 0].view(2, 1, 1) + 2.05
  far_valid = gap_fh._cand_valid & (gap_fh._cand_pos_w[..., 0] > far_edge_x)
  assert far_valid.any(dim=-1).all(), "Expected far-side foothold candidates across 0.75 m hard gap"
  gap_env.close()

  # 4. Verify recess_margin=0.55 retains Step +2 (-0.40 m) on hard descending stairs with +6 cm lift.
  desc_cfg = load_env_cfg("CReF-G1-Full", play=False)
  desc_cfg.scene.num_envs = 2
  desc_cfg.scene.terrain = make_cref_eval_terrain_cfg("stairs", "hard")
  desc_cfg.terminations.pop("out_of_terrain_bounds", None)
  desc_cfg.terminations.pop("heading_deviation", None)
  desc_cfg.terminations.pop("stalled", None)
  desc_cfg.curriculum = {}
  desc_env = ManagerBasedRlEnv(cfg=desc_cfg, device="cuda:0")
  desc_env.reset()
  desc_robot = desc_env.scene["robot"]
  # Top landing spans local x in [4.90, 6.40] at z=1.60 m (spawn_x=1.20 -> origin + [3.70, 5.20]).
  # Descending steps: step 1 [6.40, 6.70] z=1.40, step 2 [6.70, 7.00] z=1.20, step 3 [7.00, 7.30] z=1.00.
  # Settle on top landing near descent edge, then lift by +0.06 m at vx=0.6 m/s.
  desc_pose = desc_robot.data.root_link_pose_w.clone()
  desc_pose[:, 0] = desc_env.scene.env_origins[:, 0] + 5.05
  desc_pose[:, 1] = desc_env.scene.env_origins[:, 1]
  desc_pose[:, 2] = 1.60 + 0.80
  desc_pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
  desc_robot.write_root_link_pose_to_sim(desc_pose)
  desc_actions = torch.zeros(2, 15, device="cuda:0")
  for _ in range(5):
    desc_env.step(desc_actions)
  desc_cmd = desc_env.command_manager.get_term("twist")
  desc_cmd.vel_command_b[:, 0] = 0.6
  desc_pose = desc_robot.data.root_link_pose_w.clone()
  desc_pose[:, 0] = desc_env.scene.env_origins[:, 0] + 5.05
  desc_pose[:, 1] = desc_env.scene.env_origins[:, 1]
  desc_pose[:, 2] += 0.06
  desc_pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda:0")
  desc_robot.write_root_link_pose_to_sim(desc_pose)
  desc_env.sim.forward()
  desc_env.sim.sense()
  desc_fh = desc_env.reward_manager.get_term_cfg("foothold_placement").func
  desc_fh(desc_env)
  desc_fh(desc_env)
  step2_valid = desc_fh._cand_valid & (torch.abs(desc_fh._cand_pos_w[..., 2] - 1.20) < 0.02)
  step3_valid = desc_fh._cand_valid & (torch.abs(desc_fh._cand_pos_w[..., 2] - 1.00) < 0.02)
  assert step2_valid.any(dim=-1).all(), "Expected Step +2 (-0.40 m) candidates on hard stair descent"
  assert not step3_valid.any(), "Step +3 (-0.60 m) plunge must remain rejected by recess_margin=0.55"
  desc_env.close()


def test_foot_edge_contact_sole_rectangle_drop_only() -> None:
  """Sole-rectangle drop-only edge penalty vs. legacy circular |dz| FCQR on the 43x7 grid."""
  from cref_mjlab.mdp.rewards import fcqr_foothold_penalty

  res = 0.04
  xs = torch.arange(-0.84, 0.84 + res * 0.5, res, dtype=torch.float32) + 0.76
  ys = torch.arange(-0.12, 0.12 + res * 0.5, res, dtype=torch.float32)
  gx, gy = torch.meshgrid(xs, ys, indexing="xy")
  offsets = torch.stack([gx.flatten(), gy.flatten(), torch.full_like(gx.flatten(), 1.5)], dim=-1)
  n_rays = offsets.shape[0]
  rel_x = offsets[:, 0]

  # 3 envs, left foot in contact only, foot-center site at z = 0.
  # env 0: stairs_down toe overhang (terrain drops 0.15 m for x > 0.03 m).
  # env 1: stairs_up toe 2 cm from next riser (terrain rises 0.15 m for x > 0.12 m).
  # env 2: flat ground.
  hits_z = torch.zeros(3, 2, n_rays)
  hits_z[0, 0] = torch.where(rel_x > 0.03, -0.15, 0.0)
  hits_z[1, 0] = torch.where(rel_x > 0.11, 0.15, 0.0)
  hit_pos_w = torch.zeros(3, 2 * n_rays, 3)
  hit_pos_w[..., 2] = hits_z.view(3, 2 * n_rays)
  force = torch.tensor([[[0.0, 0.0, -200.0], [0.0, 0.0, 0.0]]] * 3)
  env = SimpleNamespace(
    num_envs=3,
    scene={
      "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(force=force)),
      "foot_pointcloud": SimpleNamespace(
        num_rays_per_frame=n_rays,
        _local_offsets=offsets,
        data=SimpleNamespace(
          hit_pos_w=hit_pos_w,
          distances=torch.ones(3, 2 * n_rays),
          frame_pos_w=torch.zeros(3, 2, 3),
        ),
      ),
    },
  )

  rect = fcqr_foothold_penalty(
    env,  # type: ignore[arg-type]
    footprint_x_range=(-0.10, 0.10),
    footprint_y_range=(-0.04, 0.04),
    drop_only=True,
  )
  # Rectangle covers x in {-0.08..0.08} x y in {-0.04, 0, 0.04}: overhang rays x in {0.04, 0.08}.
  assert torch.allclose(rect, torch.tensor([2.0 / 5.0, 0.0, 0.0]), atol=1e-5)

  legacy = fcqr_foothold_penalty(env)  # type: ignore[arg-type]
  # Legacy 28-ray circle: overhang rays x=0.04 (5), 0.08 (5), 0.12 (1); rising riser at x=0.12.
  assert torch.allclose(legacy, torch.tensor([11.0 / 28.0, 1.0 / 28.0, 0.0]), atol=1e-5)

  # Ray misses under the sole count as unsupported drops.
  env.scene["foot_pointcloud"].data.distances[2, : n_rays][rel_x < -0.05] = -1.0
  rect_miss = fcqr_foothold_penalty(
    env,  # type: ignore[arg-type]
    footprint_x_range=(-0.10, 0.10),
    footprint_y_range=(-0.04, 0.04),
    drop_only=True,
  )
  assert rect_miss[2].item() == pytest.approx(1.0 / 5.0, abs=1e-5)
