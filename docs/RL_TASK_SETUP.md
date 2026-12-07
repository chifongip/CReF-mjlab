# CReF Unitree G1 RL Task Setup Summary

This document summarizes the complete reinforcement learning task configuration for reproducing **CReF** (`docs/2603.29452v1.pdf`) on the **Unitree G1** in `CReF-mjlab`.

Primary configuration sources:
- Environment & MDP config: `src/cref_mjlab/tasks/g1_cref_env_cfg.py`
- Task registry: `src/cref_mjlab/tasks/__init__.py`
- Robot & hardware constants: `src/cref_mjlab/robots/g1.py`, `src/cref_mjlab/assets/robots/g1/g1_model.json`
- Depth & raycast sensors: `src/cref_mjlab/sensors/depth_buffer.py`, `src/cref_mjlab/sensors/raycast_patterns.py`
- Rewards & foothold placement: `src/cref_mjlab/mdp/rewards.py`, `src/cref_mjlab/mdp/foothold.py`
- Commands, events, terminations, curriculums: `src/cref_mjlab/mdp/commands.py`, `src/cref_mjlab/mdp/events.py`, `src/cref_mjlab/mdp/terminations.py`, `src/cref_mjlab/mdp/curriculums.py`
- Terrains: `src/cref_mjlab/terrains/config.py`, `stairs.py`, `gap.py`, `platform.py`
- Policy, critic, PPO & eval utils: `src/cref_mjlab/rl/config.py`, `modules.py`, `actor.py`, `ppo.py`, `eval_utils.py`

---

## 1. Registered Tasks & Variants

| Task ID | Actor Ablation | Foothold Reward | Purpose |
| :--- | :--- | :--- | :--- |
| `CReF-G1-Full` | `full` (Cross-Attn + GRF + GRU + Highway Gate) | Foothold placement (Eq. 17–23) | Full CReF method |
| `CReF-G1-NoCrossAttn` | `no_cross_attn` (mean-pooled depth tokens) | Foothold placement (Eq. 17–23) | Table II / III ablation |
| `CReF-G1-NoGRF` | `no_grf` (matched residual MLP block) | Foothold placement (Eq. 17–23) | Table II / III ablation |
| `CReF-G1-NoHighwayGate` | `no_highway_gate` (direct GRU readout) | Foothold placement (Eq. 17–23) | Table II / III ablation |
| `CReF-G1-FCQR` | `full` | FCQR penalty baseline | Fig. 4 foothold comparison |
| `CReF-G1-Flat` | `full` (Cross-Attn + GRF + GRU + Highway Gate) | Foothold placement (Eq. 17–23) | Flat-plane-only gait diagnostic (`terrain_type="plane"`, no curriculum, keeps omni-heading `0.0–1.0 m/s` command, uniform spawn, and `ang_vel_tracking = 2.5`) |

---

## 2. Simulation, Timing & Episode Settings

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Physics timestep (`physics_dt_s`) | `0.005 s` (200 Hz) | From `g1_model.json` |
| Control decimation | `4` | Policy step `step_dt = 0.02 s` (**50 Hz**) |
| Episode length (`episode_length_s`) | `20.0 s` | `1000` control steps per episode |
| Default `num_envs` | `4096` | Training default (overridable via `--env.scene.num-envs`) |
| `env_spacing` | `2.5 m` | Used for plane terrains; generator uses grid origins |
| `nconmax` | `96` | MuJoCo-Warp max contacts per world (33-primitive capsule collision model including 7 capsules/foot) |
| `njmax` | `512` | MuJoCo-Warp max constraint rows (`nefc`) per world (prevents `128`-row default overflow under pyramidal foot contacts + joint limits on obstacles) |
| `nccdmax` | `4` | MuJoCo-Warp max convex collision contacts per world |
| `contact_sensor_maxmatch` | `64` | MuJoCo-Warp contact match buffer |
| `ccd_iterations` | `50` | MuJoCo convex collision iterations |
| Training depth clip (`spec_fn`) | `znear = 0.05 m`, `zfar = 3.05 m` | Applied when `play=False` (`stat.extent = 1.0`) so `RenderContext.zfar = 3.05 m` matches `d_max = 3.0 m` for faster BVH ray early-out; omitted in `play=True` |
| `scale_rewards_by_dt` | `True` | Standard MJLab reward integration (`r * step_dt`) |

---

## 3. Robot Hardware & Action Space

- **Robot model**: Unitree G1 29-DoF (`g1_29dof_rev_1_0.urdf`, SHA-256 verified), initialized at `pos = (0.0, 0.0, 0.8)`, `quat_xyzw = (0.0, 0.0, 0.0, 1.0)`.
- **Collision model**: 33 analytic primitives in `group = 3` matching `unitree_g1/xmls/g1.xml` (`contype = 1`, `conaffinity = 1`, with 4 contact excludes: `pelvis`–`{left,right}_hip_roll_link` and `{left,right}_elbow_link`–`{left,right}_wrist_pitch_link`):
  - **Body/limb (19 geoms, `condim = 1`, `priority = 0`)**: `pelvis_collision` & `head_collision` spheres, plus capsules for `torso_collision`, `{left,right}_{hip,thigh,shin,linkage_brace,shoulder_yaw,elbow_yaw,wrist,hand}_collision`.
  - **Feet (14 geoms, `condim = 3`, `priority = 1`, default `friction = 0.6`)**: 7 sole capsules per foot (`{left,right}_foot[1-7]_collision`, `radius = 0.01 m`, centered at `z = -0.025 m` so sole plane sits at `z = -0.035 m`).
- **Actuators**: All 29 joints use `BuiltinMotorActuatorCfg` with `effort_limits_nm`, `joint_armature`, and `soft_joint_pos_limit_factor = 0.95` from `g1_model.json`.
- **Policy action space (`lower_body_pos`, `G1LowerBodyPdAction`)**: **$n_a = 15$ DoFs** (`lower_body_joint_names`: 12 leg joints + 3 waist joints).
- **Action parameterization**:
  - `q_target_lower = q0_lower + 0.25 * clip(a_t, -100.0, 100.0)` (`action_scale = 0.25`, `action_clip = 100.0`).
  - Upper-body 14 arm joints (`upper_body_joint_names`) are held at their nominal standing pose `q0_upper = 0.0` via physics-rate PD.
  - Action delay randomization is disabled (`randomize_delay = False`).
  - Low-level physics-rate torque: `tau = clip(kp * (q_target - q) - kd * qdot, -effort_limit, effort_limit)`.

| Joint Group | Count | `kp` (N·m/rad) | `kd` (N·m·s/rad) | Effort Limit (N·m) | Vel Limit (rad/s) | Nominal `q0` (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hip pitch / yaw | 4 | `100.0` | `2.0` | `88.0` | `32.0` | `-0.1` (pitch), `0.0` (yaw) |
| Hip roll | 2 | `100.0` | `2.0` | `139.0` | `20.0` | `0.0` |
| Knee | 2 | `150.0` | `4.0` | `139.0` | `20.0` | `0.3` |
| Ankle pitch / roll | 4 | `40.0` | `2.0` | `35.0` | `30.0` | `-0.2` (pitch), `0.0` (roll) |
| Waist yaw | 1 | `200.0` | `5.0` | `88.0` | `32.0` | `0.0` |
| Waist roll / pitch | 2 | `40.0` | `5.0` | `35.0` | `30.0` | `0.0` |
| Shoulders / elbows (held) | 10 | `40.0` | `1.0` | `25.0` | `37.0` | `0.0` |
| Wrists (held) | 4 | `40.0` | `1.0` | `5.0` | `22.0` | `0.0` |

---

## 4. Sensors

| Sensor Name | Type | Attachment / Frame | Configuration |
| :--- | :--- | :--- | :--- |
| `cam_front_depth` | `CameraSensorCfg` | `robot/torso_link`, `pos=(0.15, 0.06, 0.02)`, `quat=(0.664463, 0.241845, -0.241845, -0.664463)` (`50°` downward pitch, Sec. III.A) | `64 × 48` (`W × H`), `fovy = 69.0°`, `data_types=("depth",)`, `enabled_geom_groups=(0, 3)` (terrain group `0` + calibrated analytic robot capsule/sphere self-occlusion in group `3`, matching Section II.D) |
| `terrain_scan` | `RayCastSensorCfg` | `robot/pelvis`, `ray_alignment="yaw"` | `ElevatedGridPatternCfg(size=(1.6, 1.0), resolution=0.1, offset=(0.2, 0.0), z_offset=1.0)` (`17 × 11 = 187` rays), `max_distance=6.0`, terrain only (`group 0`) |
| `foot_pointcloud` | `RayCastSensorCfg` | Sites `(left_foot_center, right_foot_center)` at `(0.04, 0, -0.035)` on `ankle_roll_link`, `ray_alignment="yaw"` | `ElevatedGridPatternCfg(size=(1.68, 0.24), resolution=0.04, offset=(0.76, 0.0), z_offset=1.5)` (`43 × 7 = 301` rays/foot, `local_x ∈ [-0.08, +1.60] m`), `max_distance=4.0`, terrain only (`group 0`) |
| `feet_ground_contact` | `ContactSensorCfg` | `^(left_ankle_roll_link|right_ankle_roll_link)$` vs. `terrain` | `fields=("found", "force")`, `reduce="netforce"` (world frame, vertical ground load via `|F_z|`), `num_slots=1` |

---

## 5. Observations

Four observation groups are output as a `TensorDict`:

| Group | Consumer | Shape | Corruption | Terms & Details |
| :--- | :--- | :---: | :---: | :--- |
| `proprio` | Actor & Estimator | `(54,)` | Enabled in train (`False` in play) | `base_ang_vel` (3, `U(-0.2, 0.2)`, `scale=0.25`), `projected_gravity` (3, `U(-0.05, 0.05)`), `command` (3), `lower_body_joint_pos_rel` (15, `U(-0.01, 0.01)`), `lower_body_joint_vel` (15, `U(-1.5, 1.5)`, `scale=0.05`), `last_action` (15); standardized via `obs_normalization=True` |
| `depth` | Actor & Estimator | `(1, 48, 64)` | Disabled (no synthetic depth noise) | `DepthObservationTerm`: **20 Hz** sample-and-hold; misses (`<= 0.0`) remapped to `d_max = 3.0 m`, clamped to `[0.1, 3.0] m`, normalized `raw / 3.0 - 0.5` |
| `critic` | Asymmetric Critic | `(244,)` | Disabled | Noise-free scaled `proprio` terms (54) + `base_lin_vel` (3, ground-truth body frame) + `terrain_height_scan` (187, `scale=1.0`); standardized via `obs_normalization=True` |
| `priv_base_lin_vel` | Velocity Estimator Loss | `(3,)` | Disabled | Ground-truth unscaled body-frame `base_lin_vel` (m/s) supervising $\hat{v}_t$ via $\ell_2$ loss |

---

## 6. Commands (`twist`)

Obstacle tasks (`CReF-G1-Full`, ablations, `CReF-G1-FCQR`) use `CReFTerrainVelocityCommandCfg` (`src/cref_mjlab/mdp/commands.py`), which enforces a `0.4 m/s` moving speed floor and aligns headings to the concentric square-tile axes `{0, ±π/2, π}` so obstacles are approached head-on rather than diagonally (avoiding `1.41×` wider corner gaps and mid-turn arrivals). `CReF-G1-Flat` uses `CReFVelocityCommandCfg` with `lin_vel_x = (0.0, 1.0)` and omni-directional heading targets.

| Field | Obstacle Tasks | `CReF-G1-Flat` | Notes |
| :--- | :--- | :--- | :--- |
| `lin_vel_x` range | `(0.4, 1.0) m/s` | `(0.0, 1.0) m/s` | Forward-only moving range (matching front-facing depth FOV); `0.4 m/s` floor prevents low-speed stalling |
| `lin_vel_y` range | `(0.0, 0.0) m/s` | `(0.0, 0.0) m/s` | Disabled lateral command (locked inert in Viser GUI; lateral drift still penalized by `lin_vel_tracking`) |
| `ang_vel_z` range | `(-1.0, 1.0) rad/s` | `(-0.5, 0.5) rad/s` | Yaw rate clamp for heading control (wider `±1.0 rad/s` on obstacles ensures `90°–180°` wrong-heading avoidance drops `ang_vel_tracking` to `~1.8%`) |
| `heading` / `heading_jitter_rad` | Episode spawn yaw (`axis ± 15°`), mid-episode `axis ± 15°` | `(-pi, pi) rad` | Locked to spawn yaw on reset (no initial turning arc); stays within `±15°` of the episode tile axis on resamples |
| `resampling_time_range` | `(4.0, 8.0) s` | `(4.0, 8.0) s` | Resampled within episodes |
| `rel_standing_envs` | `0.1` | `0.1` | 10% zero-velocity standing environments |
| `rel_heading_envs` | `1.0` | `1.0` | 100% of moving environments track a closed-loop target heading |
| `rel_forward_envs` | `0.0` | `0.0` | Disabled so MJLab does not turn off heading lock on forward envs |
| `heading_command` | `True` | `True` | Closed-loop heading control (`heading_control_stiffness = 1.0` on obstacles, `0.5` on flat) |

---

## 7. Reward Functions (Table I + Foothold Placement + G1 Torso Stability)

All **21 terms** from Table I of the paper (with G1-native geometry targets `TARGET_BASE_HEIGHT = 0.75 m`, `TARGET_FEET_Y_DISTANCE = 0.24 m` and empirically calibrated G1 gait weights documented in [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md)), plus **2 G1 torso stability terms** (adapted from `RPL-mjlab`) and **1 G1 dense single-support swing clearance term** (`feet_swing_clearance`):

| Term Name | Expression / Implementation | Weight | Key Constants / Notes |
| :--- | :--- | :---: | :--- |
| `lin_vel_tracking` | $\exp(-(\mathbb{I}_s \|e_v\|_1 + (1-\mathbb{I}_s)\|e_v\|_2^2)/\sigma_v)$ | `2.5` | $\sigma_v = 0.25$, $v_s = 0.2\text{ m/s}$ |
| `ang_vel_tracking` | $\exp(-(\omega_z - \omega_z^{\text{cmd}})^2/\sigma_\omega)$ | `2.5` | $\sigma_\omega = 0.25$; matches `lin_vel_tracking = 2.5` to prevent sharp-turn flat-pad obstacle avoidance |
| `orientation` | $\exp(-10 \|r_{xy}^{\text{grav}}\|_2)$ | `1.0` | Pelvis projected gravity XY norm |
| `torso_orientation` | $\exp(-(\|r_{xy}^{\text{grav, torso}}\|_2^2 + q_{\text{waist\_yaw}}^2)/0.05)$ | `1.0` | G1 `torso_link` uprightness + `waist_yaw_joint` alignment (from `RPL-mjlab`) |
| `feet_contact` | $\mathbb{I}_{\text{stand}} + (1 - \mathbb{I}_{\text{stand}})\mathbb{I}_{\text{single}}^{0.2\text{s}}$ | `1.5` | $u_s = 0.1\text{ m/s}$, 10-step (`0.2 s`) single-foot history with 2-step OR `contact_filt` on `|F_z| > 1 N` |
| `feet_swing_clearance` | $\mathbb{I}_{\text{moving}}\mathbb{I}_{\text{single}}\mathbb{I}(\max(v_{\text{fwd}}, v_{\text{up}}) \ge 0.2)\operatorname{clamp}(z^{\text{sole}} - \max_k z_k^{\text{terr}}, 0, h)/h$ | `0.5` | G1 terrain-relative single-support clearance (`FeetSwingClearanceReward`) over `foot_pointcloud` rays `x ∈ [-0.08, 0.20] m`, `h = 0.10 m`, `min_progress_speed = 0.2 m/s`, 2-step OR `contact_filt` on `|F_z| > 1 N` |
| `feet_y_distance` | $\exp(-10 \|d_y^{\text{feet}} - 0.24\|)$ | `0.1` | Yaw-invariant lateral ankle separation |
| `foothold_placement` | $\sum_f I_{\text{td}}^f \exp(-d_{xz}^f / s_{xz})$ (Eq. 23) | `3.0` | G1-calibrated weight (`s_xz = 0.05 m`, preserves $w_{\text{fh}} < 0.45\,|w_{\text{air}}| = 3.6$, center-based stance-aware forward gating); replaced by `foothold_fcqr` (`-2.0`, `foot_radius = 0.12 m`) in `CReF-G1-FCQR` |
| `base_height` | $\exp(-10 \|(z^{\text{base}} - \bar{z}^{\text{supp}}) - 0.75\|)$ (Eq. 5) | `0.8` | Support threshold $|F_z^f| > 1\text{ N}$; zero-contact fallback $\min(z^f)$ |
| `lin_vel_z` | $v_z^2$ | `-0.4` | Base vertical velocity (relaxed from `-1.0` for continuous step-over-step stair climbing) |
| `ang_vel_xy` | $\|\omega_{xy}\|^2$ | `-0.05` | Pelvis roll/pitch angular velocity |
| `torso_ang_vel_xy` | $\|\omega_{xy}^{\text{torso, body}}\|^2$ | `-0.2` | G1 `torso_link` roll/pitch angular velocity damping (from `RPL-mjlab`) |
| `joint_vel` | $\|\dot{q}_{15}\|^2$ | `-3e-4` | 15 controlled lower-body joints (G1-calibrated from `-1e-3`) |
| `action_rate` | $\|a_t - a_{t-1}\|^2$ | `-0.01` | First-order action difference |
| `action_smoothness` | $\|a_t - 2a_{t-1} + a_{t-2}\|^2$ | `-0.01` | Second-order action difference |
| `feet_air_time` | $\sum_f \mathbb{I}_{\text{first}}^f ([0.5 - T_{\text{air}}^f]_+ + 0.5[T_{\text{air}}^f - 0.9]_+)$ | `-8.0` | `FeetAirTimeReward`: two-sided `[0.5, 0.9] s` deadband (`overshoot_weight = 0.5`, accommodating long gap/platform strides), 2-step OR `contact_filt` on `|F_z| > 1 N`, moving-command gate `||u_cmd|| >= 0.1` |
| `foot_slip` | $\sum_f \mathbb{I}(\|F^f\| > 5) \|v_{xyz}^f\|$ | `-0.2` | 3D foot slip speed during `> 5 N` contact (Table I) |
| `foot_impact_acc` | $\sum_f \mathbb{I}(\|F_z^f\| > 1) [\|\dot{v}_z^f\| - a_0]_+$ | `-0.5` | $a_0 = 75.0\text{ m/s}^2$ (`≈ 1.5 m/s` touchdown at `50 Hz`, preventing step-down over-penalization) |
| `foot_impact_vel` | $\sum_f \mathbb{I}(\|F_z^f\| > 1) [v_{\text{imp},z}^f - v_0]_+$ | `-1.5` | `FootImpactVelReward`: $v_0 = 1.0\text{ m/s}$, pre-impact $\max(|v_{z,t-1}^f|, |v_{z,t}^f|)$ at touchdown |
| `dof_pos_limits` | $\sum_j ([q_j^{\min} - q_j]_+ + [q_j - q_j^{\max}]_+)$ | `-10.0` | Soft limits (`0.95` factor) on 15 lower-body DoFs |
| `dof_vel_limits` | $\sum_j [\|\dot{q}_j\| - \dot{q}_j^{\max}]_+$ | `-0.6` | Velocity limits from `g1_model.json` on 15 DoFs |
| `hip_pos` | $\sum_{j \in \mathcal{J}_{\text{hip } x/z}} (q_j - q_j^0)^2$ | `-1.5` | Left/right hip roll & yaw joints (G1-calibrated from `-7.0`) |
| `ankle_pos` | $\sum_{j \in \mathcal{J}_{\text{ank } x}} (q_j - q_j^0)^2$ | `-2.0` | Left/right ankle roll joints (G1-calibrated from `-10.0`) |
| `stumble` | $\mathbb{I}(\exists f : \|F_{xy}^f\| > 5 \|F_z^f\| \land \|F_{xy}^f\| > 1)$ | `-10.0` | Horizontal impact vs. normal force |

**Foothold Placement Parameters (`FootholdPlacementReward`)**:
- Forward gating (center-based & stance-aware): `mu_local_x >= x_base + min(0.5 * max(v_x_cmd, 0), 0.20) - 1e-4`, where `x_base = max(0, x_stance_local)` when the opposite foot is in contact (else `0.0`), `forward_gate_time_s = 0.5 s`, `forward_margin_max = 0.20 m`, and `forward_eps = 1e-4 m` absorbs `float32` grid/rotation rounding at exact `4 cm` multiples. Gating on the window center after full-window extraction removes the `+0.12 m` half-window shift that previously skipped Step `k+1` at `v_x_cmd > 0.42 m/s`, while stance-awareness prevents same-step (`Step k`) candidates during alternating stair strides.
- Candidate windows: `7 × 3` grid cells (`24 cm × 8 cm` center-to-center span at `4 cm` stride), `min_points_per_window = 21` (requires full valid `7 × 3` windows so partial boundary slivers straddling missing rays are rejected).
- Acceptance thresholds (Eq. 20): roughness `r_th = 0.015 m`, horizontality `eta_th = 0.95`, non-recessed `h_min = z_foot_liftoff - 0.55 m` (`recess_margin = 0.55 m`, accommodating `0.40–0.46 m` hard/OOD descents with 2-step liftoff vertical rise while rejecting `-0.60 m` 3-step plunges and `-1.50 m` gap pits).
- Closed-form 3×3 symmetric eigensolver (`_sym_eigh_3x3_smallest`), refreshed **only at liftoff** using 2-step OR `contact_filt` (`contact_force_threshold = 5.0 N`), evaluated at touchdown with `s_xz = 0.05 m` and forward-command gate `v_x_cmd >= 0.1 m/s` (`min_cmd_speed = 0.1`, preventing standing, pure in-place turns, and lateral/backward commands from farming forward candidates at `forward_min_x = 0`).
- Playback debug visualization (`debug_vis`): disabled during training (`False`), enabled in `play=True` (`True`, toggleable via Viser's `Debug Viz -> foothold_placement` checkbox); renders spheres only for all current valid liftoff candidates (yellow, larger in swing and muted in stance, with no live swing target preview) together with the last `10` completed touchdowns across both feet (`vis_history_len = 10`), showing each selected candidate at touchdown (green sphere) and actual foot placement at touchdown (cyan sphere for left foot, orange sphere for right foot).

---

## 8. Terrains & Curriculums

### Training Terrain Grid (`make_cref_train_terrain_cfg`)
- Omni-directional obstacle curriculum grid matching `RPL-mjlab` & CReF Fig. 3: **10 difficulty rows × 4 obstacle columns** (no dedicated flat column), `8.0 m × 8.0 m` active square tiles + `1.0 m` flat connectors (`9.0 m × 9.0 m` pitch), outer border `2.0 m`, `max_init_terrain_level = 0`.
- Robot spawns on the `2.0 m × 2.0 m` central platform (`reset_root_state_tile_axis`): faces a sampled tile axis `k·π/2 ± 15°` and starts `0.6 m` behind the tile center along that heading (`±0.25 m` lateral), giving a `1.4–1.6 m` straight run-up to the first obstacle without an initial turning arc.

| Terrain Type | Proportion | Parameter Range (Difficulty `0.0 -> 1.0`) | Geometry Details |
| :--- | :---: | :--- | :--- |
| `stairs_up` (`CReFPyramidStairsTerrainCfg`) | `0.25` | `riser ∈ [0.02, 0.20] m`, `tread = 0.30 m` | 4-sided recessed pyramid stairs ascending outward (10 steps) |
| `stairs_down` (`CReFPyramidStairsTerrainCfg`) | `0.25` | `riser ∈ [0.02, 0.20] m`, `tread = 0.30 m` | 4-sided raised pyramid stairs descending outward (10 steps) |
| `gap` (`CReFConcentricGapTerrainCfg`) | `0.25` | `width ∈ [0.10, 0.75] m` | 2 concentric square moat gaps (`1.2 m` landing ring, pit at `z = -1.5 m`) |
| `platform` (`CReFConcentricPlatformTerrainCfg`) | `0.25` | `height ∈ [0.02, 0.40] m` | Concentric `1.5 m`-wide raised square ring (step-up + step-down in all directions) |

### Evaluation Terrain Suite (`make_cref_eval_terrain_cfg`, Table II)
- Linear `14.0 m × 4.0 m` evaluation tracks (`CReFStairsTerrainCfg`, `CReFGapTerrainCfg`, `CReFPlatformTerrainCfg`):
  - `stairs`: Easy `10/30 cm`, Medium `15/30 cm`, Hard `20/30 cm`, OOD `23/30 cm`.
  - `gap`: Easy `30 cm`, Medium `50 cm`, Hard `75 cm`, OOD `80 cm`.
  - `platform`: Easy `20 cm`, Medium `30 cm`, Hard `40 cm`, OOD `43 cm`.

### Curriculum (`terrain_levels`)
- Uses `cref_mjlab.mdp.curriculums.cref_terrain_levels_vel(command_name="twist")`:
  - Promotes (`+1` difficulty row) when walked distance from episode start exceeds `min(0.8 * commanded_distance, 3.0 m)` (with `commanded_distance >= 1.0 m`), aligned with `RPL-mjlab`'s reachable promotion distance on `8 m` tiles.
  - Demotes (`-1` row) when walked distance is `< min(0.5 * commanded_distance, 2.0 m)` and not promoted, preventing spurious demotions after traversing an obstacle over `20 s` episodes.

---

## 9. Domain Randomization & Events

| Event Name | Mode | Function | Parameters |
| :--- | :--- | :--- | :--- |
| `reset_base` | `reset` | `reset_root_state_tile_axis` (`reset_root_state_uniform` on flat) | Obstacle tasks: `back_offset_m = 0.6`, `lateral ∈ [-0.25, 0.25] m`, `z ∈ [0.0, 0.02] m`, `yaw = k·π/2 ± 15°`; flat task: `x, y ∈ [-0.6, 0.6] m`, `z ∈ [0.0, 0.02] m`, `yaw ∈ [-π, π]` |
| `reset_robot_joints` | `reset` | `reset_joints_by_offset` | `position_range = (-0.05, 0.05) rad`, `velocity_range = (0.0, 0.0)` |
| `push_robot` | `interval` (`5.0–10.0 s`) | `push_by_setting_velocity` | `v_x, v_y ∈ [-0.4, 0.4] m/s`, `v_z ∈ [-0.2, 0.2] m/s`, `roll, pitch ∈ [-0.3, 0.3] rad/s`, `yaw ∈ [-0.4, 0.4] rad/s` |
| `foot_friction` | `startup` | `dr.geom_friction` | `r"^(left\|right)_foot[1-7]_collision$"`, `operation="abs"`, `ranges=(0.4, 1.2)`, `shared_random=True` |
| `base_inertia` | `startup` | `dr.pseudo_inertia` | `torso_link`: `alpha_range=(-0.08, 0.08)` (mass/inertia scale $e^{2\alpha} \in [0.852, 1.174]$), COM shifts `t1, t2 ∈ [-0.025, 0.025] m`, `t3 ∈ [-0.03, 0.03] m` |

*(Plus proprioceptive uniform observation noise in Section 5; zero synthetic depth corruption per Section II.D of the paper.)*

---

## 10. Termination Conditions

| Term Name | Condition | `time_out` (Bootstrap Value) |
| :--- | :--- | :---: |
| `time_out` | `episode_length_buf >= max_episode_length` (`20.0 s`) | `True` |
| `bad_orientation` | Tilt angle from world vertical `> 1.2 rad` | `False` |
| `root_height_below_feet` | `pelvis_z - min(left_ankle_z, right_ankle_z) < 0.35 m` | `False` |
| `out_of_terrain_bounds` | Robot exits generated terrain grid footprint (`margin = 0.3 m`) | `True` |

---

## 11. Play Overrides & RL / PPO Hyperparameters

### Play / Evaluation Overrides (`play=True`)
- `scene.num_envs = 1` (overridable via `uv run play ... --num-envs N`), `episode_length_s = 1e9`, `observations["proprio"].enable_corruption = False`, and `rewards["foothold_placement"].params["debug_vis"] = True` (when `foothold_placement` is active).
- Removes `push_robot` event, `out_of_terrain_bounds` termination, and `curriculum`; prepends `randomize_terrain` (`mode="reset"`) ahead of `reset_base` for interactive playback on generated terrains (omitted on `CReF-G1-Flat` plane terrain, and popped automatically by `cref_mjlab.rl.eval_utils.make_eval_env_and_actor` for deterministic benchmark runs).
- Sets `terrain_generator.curriculum = False`, `num_rows = 4`, `num_cols = 4` (when `terrain_generator` is present).
- **Viewer (`ViewerConfig`)**: Tracks `robot/torso_link` (`origin_type = ASSET_BODY`, `entity_name = "robot"`, `body_name = "torso_link"`, `distance = 3.0`, `elevation = -5.0`, `azimuth = 90.0`) with `reward_bar_max_terms = 25` so all 24 reward terms display in Viser.
- **Checkpoints & Playback (`CReFOnPolicyRunner`, `CReFRunnerCfg`)**:
  - All six tasks write under `experiment_name = "cref_g1"` with variant-scoped `load_run = ".*_{run_name}$"` so `--checkpoint-file latest` and `--agent.resume True` stay isolated per task variant.
  - `CReFOnPolicyRunner.load()` supports both full training checkpoints and lightweight actor-only playback checkpoints (also exportable via `save_playback_checkpoint()`), preserves `common_step_counter` during actor-only playback (`load_cfg={"actor": True}`), and resets recurrent hidden states + depth rollout caches on weight load/hot-swap.

### CReF Actor, Critic & `CReFPPO` (`src/cref_mjlab/rl/config.py`)
- **Actor (`CReFActorModel`)**:
  - Depth tokenizer $\mathcal{T}_\theta$: CNN `1→32 (k=5,s=2) → 64 (k=3,s=2) → 128 (k=3,s=2)` (ELU) + optional learned 2D pos embedding (`use_pos_embed=True`, `[1, 48, 128]`) $\to 48 \times 128$ tokens (evaluated only on valid unpadded trajectory steps during PPO updates).
  - Depth compressor $\mathcal{C}_\psi$: CNN `1→16→32→64` (ELU) + `AdaptiveAvgPool2d(2,2)` + `Linear(256, 32)`.
  - Velocity estimator: `LSTM(54+32=86, 128) → Linear(128, 3)`, detached before $\mathcal{P}_\phi$, supervised by `vel_estimator_loss_coef = 1.0`.
  - Proprio tokenizer $\mathcal{P}_\phi$: MLP `57 → 128 → 128` (ELU).
  - **Cross-Modal Attention**: Single-projection 4-head `nn.MultiheadAttention(embed_dim=128, num_heads=4, bias=False)` (`head_dim=32`) with `q = LN(e_p)` and `k = v = LN(z_d)` $\to x_t \in \mathbb{R}^{256}$ (matching Eq. 9–11 without duplicate Q/K/V linear layers).
  - **Contact & Foothold Detection**: Uses `foot_vertical_contact_mask` (`|F_z^f| > threshold`) for MuJoCo `netforce` primary→secondary sign, and `ElevatedGridPatternCfg` vertical ray origins (`+1.5 m` on `foot_pointcloud`, `+1.0 m` on `terrain_scan`) so elevated treads/platforms are always struck from above.
  - **Evaluation Utilities (`cref_mjlab.rl.eval_utils`)**: Configures fixed forward commands in `env_cfg.commands["twist"]` and aligns `reset_base` to `+X` (`yaw = 0`, `y ∈ [-0.3, 0.3] m`) for linear evaluation tracks prior to env construction, tracks pre-reset traversal displacement before `vec_env.step()` auto-resets, and exports evaluation helpers cleanly for standalone scripts in `scripts/`.
  - GRF: `LayerNorm(256) → Linear(256, 256) → ELU → Linear(256, 512)` $\to c_t, g_t \in \mathbb{R}^{256}$.
  - Recurrent Fusion: `GRU(256, 256) → Linear(256, 256, bias=False)` + Highway Gate `Linear(512, 256) + Sigmoid`.
  - Policy Head: MLP `[512, 256, 128] → 15` (ELU) + scalar `GaussianDistribution(init_std=1.0)`.
- **Asymmetric Critic (`MLPModel`)**: `[512, 256, 128] → 1` (ELU) on `244`-d `critic` observation (`obs_normalization = True`; actor `proprio` also uses `obs_normalization = True`, while `depth` remains `raw / d_max - 0.5`).
- **PPO (`CReFPPO`)**: `num_steps_per_env = 24`, `num_learning_epochs = 5`, `num_mini_batches = 4`, BF16 mixed precision (`use_mixed_precision = True` for the actor visual/multimodal/recurrent backbone, with `policy_mlp`, `critic`, `GaussianDistribution`, `KL`, `ratio`, and all losses computed strictly in FP32; overridable via CLI), fused CUDA Adam, exact temporal depth/KV frame deduplication, `learning_rate = 1e-3` (`adaptive`, `desired_kl = 0.02`, `min_learning_rate = 5e-5`), `gamma = 0.99`, `lam = 0.95`, `clip_param = 0.2`, `entropy_coef = 0.002`, `value_loss_coef = 1.0`, `use_clipped_value_loss = True`, `max_grad_norm = 1.0`, `max_iterations = 20000`, `save_interval = 200`.
- **Multi-GPU Training (`torchrunx` + NCCL)**: Supported via `uv run train <task> --gpu-ids all` (or `--gpu-ids [0,1]`), with `--env.scene.num-envs` specifying environments **per GPU**. `CReFPPO.broadcast_parameters()` and `CReFPPO.reduce_parameters()` use zero-copy NHWC flattening for `torch.channels_last` 4D Conv2d weights/gradients so NCCL/Gloo collectives preserve `channels_last` layout without view-stride errors, while `CReFOnPolicyRunner.load()` defaults `map_location` to `self.device` so each rank loads resumed checkpoints directly onto its own GPU.

---

## 12. MuJoCo Sim2Sim (`src/cref_mjlab/sim2sim/`)

- **Architecture**: Standalone two-process MuJoCo sim2sim (`./sim2sim-env.sh sim` + `./sim2sim-env.sh policy`) communicating via Unitree SDK2 loopback DDS (`rt/lowstate`, `rt/lowcmd`, `rt/wirelesscontroller`, domain `0`, `lo`) and read-only POSIX shared memory (`depth_img_shm`, `[1, 1, 48, 64]` float32) — no `holosoma` dependency.
- **Physics & Camera Parity**: `SIMULATE_DT = 0.005 s` (200 Hz), `VIEWER_DT = 0.02 s` (50 Hz); robot MJCF (`src/cref_mjlab/assets/sim2sim/g1_29dof_cref.xml`) is generated directly from `build_g1_sim2sim_spec()` / `build_g1_spec()` so body masses, inertias, joint armatures, all 33 collision primitives (including 7 sole capsules per foot), 4 contact excludes, 29 motor effort limits, and `cam_front_depth` (`pos = (0.15, 0.06, 0.02)`, `quat = (0.664463, 0.241845, -0.241845, -0.664463)`, `fovy = 69.0°`, `64 × 48`, `20 Hz`, `clip [0.1, 3.0] / 3.0 - 0.5`) match training 1-to-1.
- **World (`scene_g1_29dof_cref_terrains.xml`)**: Robot spawns standing on flat ground at `(0.0, 0.0, 0.80)` facing `+X` with all four CReF terrain types arranged in a single straight line along `Y = 0.0`: ascending stairs (`5 × 0.15 m` riser, `0.30 m` tread) → gap terrain (`0.35 m` and `0.50 m` gaps at `z = 0.75 m`) → descending stairs (`5 × 0.15 m` drops, `0.30 m` tread) → raised platforms (`0.25 m` and `0.35 m`, `2.0 m` apart).
- **ONNX Export & Validation**: Export `.pt` checkpoints via `scripts/export_onnx.py` and run headless closed-loop checks via `scripts/check_sim2sim.py`.
