"""End-to-end MJLab environment + CReFPPO training & checkpoint smoke tests."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls

import cref_mjlab.tasks  # noqa: F401
from cref_mjlab.rl import CReFOnPolicyRunner


def test_all_cref_tasks_registered() -> None:
  tasks = set(list_tasks())
  for task_id in (
    "CReF-G1-Full",
    "CReF-G1-NoCrossAttn",
    "CReF-G1-NoGRF",
    "CReF-G1-NoHighwayGate",
    "CReF-G1-FCQR",
    "CReF-G1-Flat",
  ):
    assert task_id in tasks


def test_rl_package_import_has_no_circular_warning() -> None:
  """Importing cref_mjlab.rl before mjlab must not emit circular-import warnings."""
  proc = subprocess.run(
    [
      sys.executable,
      "-c",
      "from cref_mjlab.rl.eval_utils import make_eval_env_and_actor; "
      "from cref_mjlab.rl import CReFOnPolicyRunner, make_cref_rl_cfg; "
      "assert make_cref_rl_cfg().actor.obs_normalization is True",
    ],
    capture_output=True,
    text=True,
    check=True,
  )
  assert "Failed to load task package" not in proc.stdout
  assert "Failed to load task package" not in proc.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for PPO smoke test")
def test_end_to_end_cref_ppo_smoke_and_checkpoint(tmp_path: Path) -> None:
  task_id = "CReF-G1-Full"
  env_cfg = load_env_cfg(task_id, play=False)
  assert env_cfg.sim.njmax == 512
  env_cfg.scene.num_envs = 32
  env_cfg.scene.terrain.terrain_type = "plane"
  env_cfg.scene.terrain.terrain_generator = None
  env_cfg.terminations.pop("out_of_terrain_bounds", None)
  env_cfg.curriculum = {}

  rl_cfg = load_rl_cfg(task_id)
  rl_cfg.num_steps_per_env = 16
  rl_cfg.max_iterations = 3
  rl_cfg.save_interval = 2
  rl_cfg.logger = "tensorboard"

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
  assert raw_env.sim._wp_data.njmax == 512
  vec_env = RslRlVecEnvWrapper(raw_env)

  runner_cls = load_runner_cls(task_id) or CReFOnPolicyRunner
  log_dir = tmp_path / "run"
  runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=str(log_dir), device="cuda:0")
  runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
  assert int(raw_env.sim._wp_data.nefc.numpy().max()) <= 512

  ckpt_path = log_dir / "model_2.pt"
  assert ckpt_path.exists()

  # Verify checkpoint reloads cleanly.
  runner.load(str(ckpt_path), map_location="cuda:0")
  vec_env.close()

  # Verify standalone CLI scripts execute cleanly against the saved checkpoint.
  repo_root = Path(__file__).resolve().parents[1]
  env = {**os.environ, "MPLCONFIGDIR": "/tmp/matplotlib"}
  common_args = [
    "--task",
    task_id,
    "--checkpoint",
    str(ckpt_path),
    "--num-envs",
    "4",
    "--duration-s",
    "0.4",
    "--device",
    "cuda:0",
  ]
  subprocess.run(
    [
      sys.executable,
      str(repo_root / "scripts" / "eval_traversal.py"),
      *common_args,
      "--categories",
      "stairs",
      "--levels",
      "hard",
    ],
    cwd=repo_root,
    env=env,
    check=True,
  )
  fh_png = tmp_path / "footholds.png"
  subprocess.run(
    [
      sys.executable,
      str(repo_root / "scripts" / "analyze_footholds.py"),
      *common_args,
      "--level",
      "hard",
      "--out",
      str(fh_png),
    ],
    cwd=repo_root,
    env=env,
    check=True,
  )
  assert fh_png.exists() and fh_png.stat().st_size > 0

  gate_png = tmp_path / "gate.png"
  subprocess.run(
    [
      sys.executable,
      str(repo_root / "scripts" / "analyze_highway_gate.py"),
      *common_args,
      "--out",
      str(gate_png),
    ],
    cwd=repo_root,
    env=env,
    check=True,
  )
  assert gate_png.exists() and gate_png.stat().st_size > 0
