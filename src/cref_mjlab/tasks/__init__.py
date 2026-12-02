"""Register CReF Unitree G1 locomotion and ablation tasks with MJLab."""

from mjlab.tasks.registry import register_mjlab_task

from cref_mjlab.rl.config import make_cref_rl_cfg
from cref_mjlab.rl.runner import CReFOnPolicyRunner
from cref_mjlab.tasks.g1_cref_env_cfg import make_g1_cref_env_cfg

register_mjlab_task(
  task_id="CReF-G1-Full",
  env_cfg=make_g1_cref_env_cfg(play=False, use_fcqr=False),
  play_env_cfg=make_g1_cref_env_cfg(play=True, use_fcqr=False),
  rl_cfg=make_cref_rl_cfg(ablation="full", run_name="full"),
  runner_cls=CReFOnPolicyRunner,
)

register_mjlab_task(
  task_id="CReF-G1-NoCrossAttn",
  env_cfg=make_g1_cref_env_cfg(play=False, use_fcqr=False),
  play_env_cfg=make_g1_cref_env_cfg(play=True, use_fcqr=False),
  rl_cfg=make_cref_rl_cfg(ablation="no_cross_attn", run_name="no_cross_attn"),
  runner_cls=CReFOnPolicyRunner,
)

register_mjlab_task(
  task_id="CReF-G1-NoGRF",
  env_cfg=make_g1_cref_env_cfg(play=False, use_fcqr=False),
  play_env_cfg=make_g1_cref_env_cfg(play=True, use_fcqr=False),
  rl_cfg=make_cref_rl_cfg(ablation="no_grf", run_name="no_grf"),
  runner_cls=CReFOnPolicyRunner,
)

register_mjlab_task(
  task_id="CReF-G1-NoHighwayGate",
  env_cfg=make_g1_cref_env_cfg(play=False, use_fcqr=False),
  play_env_cfg=make_g1_cref_env_cfg(play=True, use_fcqr=False),
  rl_cfg=make_cref_rl_cfg(ablation="no_highway_gate", run_name="no_highway_gate"),
  runner_cls=CReFOnPolicyRunner,
)

register_mjlab_task(
  task_id="CReF-G1-FCQR",
  env_cfg=make_g1_cref_env_cfg(play=False, use_fcqr=True),
  play_env_cfg=make_g1_cref_env_cfg(play=True, use_fcqr=True),
  rl_cfg=make_cref_rl_cfg(ablation="full", run_name="fcqr"),
  runner_cls=CReFOnPolicyRunner,
)

register_mjlab_task(
  task_id="CReF-G1-Flat",
  env_cfg=make_g1_cref_env_cfg(play=False, use_fcqr=False, flat_only=True),
  play_env_cfg=make_g1_cref_env_cfg(play=True, use_fcqr=False, flat_only=True),
  rl_cfg=make_cref_rl_cfg(ablation="full", run_name="flat"),
  runner_cls=CReFOnPolicyRunner,
)
