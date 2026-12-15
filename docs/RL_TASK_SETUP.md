# CReF Unitree G1 — Paper-to-Code & RL Task Specification

Single source of truth for the **CReF** (`docs/2603.29452v1.pdf`) reproduction on the **Unitree G1** in MJLab (`../mjlab`, MuJoCo-Warp, `rsl-rl-lib==5.5.2`). For workflows and commands, see [README.md](../README.md). For G1 reward tuning rationale and exploit guardrails, see [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md).

---

## 1. Repository Layout & Registered Tasks

```text
src/cref_mjlab/
├── assets/
│   ├── robots/g1/          # Unitree G1 29-DoF URDF, meshes, g1_model.json (SHA-256 verified)
│   └── sim2sim/            # Generated sim2sim MJCF & linear terrain course XML
├── robots/g1.py            # build_g1_spec(), make_g1_cfg(), 33 collision primitives, sites, cam_front_depth
├── sensors/                # 20 Hz DepthBuffer (depth_buffer.py), ElevatedGridPatternCfg (raycast_patterns.py)
├── terrains/               # stairs.py, gap.py, platform.py, config.py (train curriculum & Table II eval)
├── mdp/                    # actions, observations, rewards, foothold (Eq. 17–23), commands, events, terminations, curriculums
├── rl/                     # config, modules (Eq. 6–16), actor, ppo, runner, eval_utils
├── sim2sim/                # Standalone 2-process MuJoCo + DDS + shared-memory depth runner
└── tasks/                  # Task registry (__init__.py) & g1_cref_env_cfg.py
scripts/                    # benchmark_env, eval_traversal, analyze_footholds, analyze_highway_gate, export_onnx, check_sim2sim, sim2sim_auto_course
tests/                      # Unit, integration, playback, and sim2sim test suites
```

| Task ID | Actor Mode | Foothold Reward | Purpose |
| :--- | :--- | :--- | :--- |
| `CReF-G1-Full` | `full` (Cross-Attn + GRF + GRU + Highway Gate) | Foothold placement (Eq. 17–23) | Full CReF method |
| `CReF-G1-NoCrossAttn` | `no_cross_attn` (mean-pooled `LN(Z_t)`) | Foothold placement (Eq. 17–23) | Table II / III ablation |
| `CReF-G1-NoGRF` | `no_grf` (matched residual MLP) | Foothold placement (Eq. 17–23) | Table II / III ablation |
| `CReF-G1-NoHighwayGate` | `no_highway_gate` (direct GRU readout) | Foothold placement (Eq. 17–23) | Table II / III ablation |
| `CReF-G1-FCQR` | `full` | FCQR penalty (`w = -2.0`, `r = 0.12 m`) | Fig. 4 foothold baseline |
| `CReF-G1-Flat` | `full` | Foothold placement (Eq. 17–23) | Flat-plane gait diagnostic (`plane`, no curriculum, omni heading, `lin_vel_x = (0.0, 1.0)`) |

---

## 2. Simulation, Robot Hardware & Action Space (Eq. 4)

### Simulation & MuJoCo-Warp Settings

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| `physics_dt_s` / `decimation` | `0.005 s` (200 Hz) / `4` | Control rate **50 Hz** (`step_dt = 0.02 s`), exact paper match |
| `episode_length_s` / `num_envs` | `20.0 s` (`1000` steps) / `4096` | CLI-overridable; `env_spacing = 2.5 m` (plane), `scale_rewards_by_dt = True` |
| Warp solver buffers | `nconmax = 96`, `njmax = 512`, `nccdmax = 4` | Prevents `nefc` overflow under pyramidal foot contacts + joint limits; `contact_sensor_maxmatch = 64`, `ccd_iterations = 50` |
| Training depth clip (`spec_fn`) | `znear = 0.05 m`, `zfar = 3.05 m` | Applied when `play=False` (`stat.extent = 1.0`) for faster BVH ray early-out; omitted in `play=True` |

### Unitree G1 Hardware & Collision Model
- **Model**: 29-DoF Unitree G1 (`g1_29dof_rev_1_0.urdf`, `g1_model.json` copied from `RPL-mjlab`, SHA-256 verified), spawned at `pos = (0, 0, 0.8)`, `quat_xyzw = (0, 0, 0, 1)`.
- **Collision primitives (`group = 3`, 33 geoms, 4 contact excludes)**: 19 body/limb spheres & capsules (`condim = 1`, `priority = 0`) + 14 foot sole capsules (`{left,right}_foot[1-7]_collision`, `condim = 3`, `priority = 1`, `friction = 0.6`, `radius = 0.01 m` at `z = -0.025 m` $\implies$ sole plane at `z = -0.035 m`). Contact excludes: `pelvis`–`{left,right}_hip_roll_link` and `{left,right}_elbow_link`–`{left,right}_wrist_pitch_link`.
- **Action space (`G1LowerBodyPdAction`, Eq. 4 adaptation)**: **$n_a = 15$** lower-body DoFs (12 leg + 3 waist) with `q_target_lower = q0_lower + 0.25 * clip(a_t, -100, 100)` (`action_scale = 0.25`, `randomize_delay = False`). Upper-body 14 arm DoFs hold `q0_upper = 0.0` via physics-rate PD: `tau = clip(kp * (q_target - q) - kd * qdot, -effort_limit, effort_limit)`, `soft_joint_pos_limit_factor = 0.95`.

| Joint Group | Count | `kp` (N·m/rad) | `kd` (N·m·s/rad) | Effort (N·m) | Vel Limit (rad/s) | Nominal `q0` (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hip pitch / yaw | 4 | `100.0` | `2.0` | `88.0` | `32.0` | `-0.1` (pitch), `0.0` (yaw) |
| Hip roll | 2 | `100.0` | `2.0` | `139.0` | `20.0` | `0.0` |
| Knee | 2 | `150.0` | `4.0` | `139.0` | `20.0` | `0.3` |
| Ankle pitch / roll | 4 | `40.0` | `2.0` | `35.0` | `30.0` | `-0.2` (pitch), `0.0` (roll) |
| Waist yaw / roll-pitch | 1 / 2 | `200.0` / `40.0` | `5.0` / `5.0` | `88.0` / `35.0` | `32.0` / `30.0` | `0.0` |
| Shoulders, elbows, wrist roll (held) | 10 | `40.0` | `1.0` | `25.0` | `37.0` | `0.0` |
| Wrist pitch / yaw (held) | 4 | `40.0` | `1.0` | `5.0` | `22.0` | `0.0` |

---

## 3. Sensors & Observations (Eq. 1–3)

### Sensors

| Sensor | Type | Attachment / Frame | Configuration & Paper Notes |
| :--- | :--- | :--- | :--- |
| `cam_front_depth` | `CameraSensorCfg` | `robot/torso_link`, `pos=(0.15, 0.06, 0.02)`, `quat=(0.664463, 0.241845, -0.241845, -0.664463)` | **`50.0°` downward pitch** (exact Sec. III.A), `64 × 48` (`W × H`), `fovy = 69.0°` (G1/`RPL-mjlab`), `enabled_geom_groups=(0, 3)` (terrain + analytic capsule self-occlusion, exact Sec. II.D) |
| `terrain_scan` | `RayCastSensorCfg` | `robot/pelvis`, `ray_alignment="yaw"` | `ElevatedGridPatternCfg(size=(1.6, 1.0), resolution=0.1, offset=(0.2, 0.0), z_offset=1.0)` (`17 × 11 = 187` rays), `max_distance=6.0`, terrain only (`group 0`) |
| `foot_pointcloud` | `RayCastSensorCfg` | `(left_foot_center, right_foot_center)` at `(0.04, 0, -0.035)` on `ankle_roll_link`, `ray_alignment="yaw"` | `ElevatedGridPatternCfg(size=(1.68, 0.24), resolution=0.04, offset=(0.76, 0.0), z_offset=1.5)` (`43 × 7 = 301` rays/foot, `local_x ∈ [-0.08, +1.60] m`), `max_distance=4.0`, terrain only (`group 0`) |
| `feet_ground_contact` | `ContactSensorCfg` | `^(left_ankle_roll_link|right_ankle_roll_link)$` vs. `terrain` | `fields=("found", "force")`, `reduce="netforce"` (world frame, vertical load via `|F_z|`), `num_slots=1` |

### Observation Groups (`TensorDict`, Eq. 1–3)

| Group | Consumer | Shape | Corruption | Terms & Normalization |
| :--- | :--- | :---: | :---: | :--- |
| `proprio` ($o_t^p$, Eq. 2) | Actor & Estimator | `(54,)` | Train only (`False` in play) | Exact Eq. (2) order: `base_ang_vel` (3, `scale=0.25`, `U(-0.2, 0.2)`), `projected_gravity` (3, `U(-0.05, 0.05)`), `command` (3), `lower_body_joint_pos_rel` (15, `U(-0.01, 0.01)`), `lower_body_joint_vel` (15, `scale=0.05`, `U(-1.5, 1.5)`), `last_action` (15); `obs_normalization=True` |
| `depth` ($D_t$, Sec. II.B.1) | Actor & Estimator | `(1, 48, 64)` | Disabled (zero noise) | `DepthObservationTerm`: **20 Hz** sample-and-hold; misses (`<= 0.0`) remapped to `d_max = 3.0 m`, clamped `[0.1, 3.0] m`, normalized `raw / 3.0 - 0.5` |
| `critic` ($s_t$, Eq. 3) | Asymmetric Critic | `(244,)` | Disabled | Noise-free scaled `proprio` (54) + body-frame `base_lin_vel` (3) + `terrain_height_scan` (187, `scale=1.0`); `obs_normalization=True` |
| `priv_base_lin_vel` ($v_t$, Eq. 7) | Velocity Estimator | `(3,)` | Disabled | Unscaled ground-truth body-frame `base_lin_vel` (m/s) for $\ell_2$ supervision |
| `priv_terrain_scan` ($m_t$, PIE/START aux.) | Terrain Recon. Head | `(187,)` | Disabled | Training-only ground-truth `terrain_scan` heights (`clamped [-1.5, 2.5] m`) supervising `y_t -> m_t` MSE (`coef = 0.5`) |

---

## 4. Commands, Terrains, Curriculum, DR & Terminations

### Velocity Commands (`twist`)
Obstacle tasks use `CReFTerrainVelocityCommandCfg` (forward-only `0.4 m/s` moving floor, tile-axis heading `{0, ±π/2, π}` locked to spawn yaw to avoid diagonal `1.41×` gaps and mid-turn obstacle arrivals). `CReF-G1-Flat` uses `CReFVelocityCommandCfg`.

| Field | Obstacle Tasks | `CReF-G1-Flat` | Notes |
| :--- | :--- | :--- | :--- |
| `lin_vel_x` / `lin_vel_y` | `(0.4, 1.0)` / `(0.0, 0.0)` m/s | `(0.0, 1.0)` / `(0.0, 0.0)` m/s | Forward-only (`v_y` inert in Viser GUI; lateral drift penalized by `lin_vel_tracking`) |
| `ang_vel_z` / `stiffness` | `(-1.0, 1.0)` rad/s / `1.0` | `(-0.5, 0.5)` rad/s / `0.5` | Closed-loop heading control (`heading_command=True`, `rel_heading_envs=1.0`, `rel_forward_envs=0.0`) |
| `heading` target | Spawn yaw (`axis ± 15°`), resamples `axis ± 15°`; `10%` episodes turn-in-place (`vx=0, \|wz\| ∈ [0.3, 1.0]`); `flat` column splits moving resamples `50/50` straight vs. free curved (`vx ∈ [0.4, 1.0], wz ∈ [-1.0, 1.0]`, `is_heading_env=False`) | `(-π, π)` rad | Resampled every `(4.0, 8.0) s`; `rel_standing_envs = 0.1` (10% standing) |

### Terrains & Curriculum
- **Training grid (`make_cref_train_terrain_cfg`, Fig. 3)**: **10 difficulty rows × 5 equal columns** (`20%` each), `8.0 m × 8.0 m` active square tiles + `1.0 m` connectors (`9.0 m` pitch), `2.0 m` border, `2.0 m` central spawn pad, `max_init_terrain_level = 1`:
  - `stairs_up` (`0.20`): 4-sided recessed pyramid stairs, `riser ∈ [0.02, 0.20] m`, `tread = 0.30 m` (10 steps).
  - `stairs_down` (`0.20`): 4-sided raised pyramid stairs, `riser ∈ [0.02, 0.20] m`, `tread = 0.30 m` (10 steps).
  - `gap` (`0.20`): 2 concentric square moats (`width ∈ [0.10, 0.75] m`, `1.2 m` landing ring, pit at `z = -1.5 m`).
  - `platform` (`0.20`): concentric `1.5 m`-wide raised square ring (`height ∈ [0.02, 0.40] m`).
  - `flat` (`0.20`): dedicated `BoxFlatTerrainCfg` column (`col 4`, `z = 0.0 m`) so sustained flat walking, standing, and in-place turning are trained in-distribution.
- **Evaluation tracks (`make_cref_eval_terrain_cfg`, Table II)**: Linear `14.0 m × 4.0 m` tracks — `stairs` (`10/15/20/23 cm` riser, `30 cm` tread), `gap` (`30/50/75/80 cm`), `platform` (`20/30/40/43 cm`).
- **Curriculum (`cref_terrain_levels_vel`)**: Promotes (`+1` row) when walked distance exceeds `min(0.8 * commanded_distance, 4.2 m)` (with `commanded_distance >= 1.0 m`) **and** the episode did not terminate by falling (`~termination_manager.terminated`); demotes (`-1` row) when `< min(0.5 * commanded_distance, 2.0 m)` and not promoted. Logs `mean`, `max`, `max_level_frac` (fraction at row 9, disambiguating `update_env_origins`'s `6.0` stationary wrap-around mean), and per-terrain means.

### Domain Randomization & Terminations

| Category | Term | Mode / Trigger | Specification |
| :--- | :--- | :--- | :--- |
| **Events / DR** | `reset_base` | `reset` | Obstacles (`reset_root_state_tile_axis`): `0.6 m` back-offset along `yaw = k·π/2 ± 15°`, `lateral ∈ [-0.25, 0.25] m`, `z ∈ [0, 0.02] m` (`1.4–1.6 m` run-up). Flat: `x, y ∈ [-0.6, 0.6] m`, `yaw ∈ [-π, π]`. |
| | `reset_robot_joints` | `reset` | `position_range = (-0.05, 0.05) rad`, `velocity_range = (0.0, 0.0)` |
| | `push_robot` | `interval` (`5–10 s`) | `v_xy ∈ [-0.4, 0.4]`, `v_z ∈ [-0.2, 0.2]` m/s; `ω_rp ∈ [-0.3, 0.3]`, `ω_yaw ∈ [-0.4, 0.4]` rad/s |
| | `foot_friction` | `startup` | `^(left\|right)_foot[1-7]_collision$`, `abs` in `(0.4, 1.2)`, `shared_random=True` |
| | `base_inertia` | `startup` | `torso_link`: `alpha ∈ [-0.08, 0.08]` (mass/inertia $\times e^{2\alpha} \in [0.852, 1.174]$), COM shift `xy ±0.025 m`, `z ±0.03 m` |
| **Terminations** | `time_out` | `time_out = True` | `episode_length_buf >= max_episode_length` (`20.0 s`) |
| | `out_of_terrain_bounds` | `time_out = True` | Exits generated terrain footprint (`mjlab` default) |
| | `bad_orientation` | `time_out = False` | Tilt angle from world vertical `> 1.2 rad` |
| | `root_height_below_feet` | `time_out = False` | `pelvis_z - min(left_ankle_z, right_ankle_z) < 0.35 m` |
| | `heading_deviation` | `time_out = False` | Obstacles only (disabled in `play`/`flat`): `\|yaw - heading_target\| > 75°` while `\|\|cmd_xy\|\| >= 0.1 m/s` |
| | `stalled` | `time_out = False` | Obstacles only (disabled in `play`/`flat`): net XY displacement `< 0.35 m` over `3.5 s` while `\|\|cmd_xy\|\| >= 0.3 m/s` |
| | `climb_same_step` | `time_out = False` | Obstacles only (disabled in `play`/`flat`, including `eval_traversal.py`): `>= 3` cumulative load-confirmed climb-up same-elevation footholds (`StanceFootholdTracker`: `-F_z >= 100 N`, `-F_z > 1.5 \|\|F_xy\|\|`, front-sole `z_sole = min(z_center, z_toe)` `> 3.5 cm` above own last foothold & `< 3.5 cm` from stance/last foothold, overtake `< 0.20 m`, `vx_cmd >= 0.3 m/s`, plus `> 3.5 cm` slip-down re-confirmation); blocks `stairs_up` curriculum promotion via `~fallen` and defeats riser brushes/kicks, toe-first pitch, foot-scuffing, hop-swap, and nosing perch-and-slip |

---

## 5. Reward Functions & Foothold Placement (Table I, Eq. 5, Eq. 17–23)

All 21 Table I terms plus 8 G1 additions (`torso_orientation`, `feet_swing_clearance`, `flat_swing_height`, `foot_edge_contact`, `torso_ang_vel_xy`, `pose`, `same_step`, `flat_gait_symmetry`) — **29** active reward terms in standard tasks (**28** in `CReF-G1-FCQR`, where `foothold_placement` + `foot_edge_contact` are replaced by `foothold_fcqr`), integrated via `r * step_dt`. See [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md) for tuning rationale and stability bounds.

| Term | Expression | Paper $w_i$ | Code $w_i$ | Status | Key Constants & Implementation Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `lin_vel_tracking` | $\exp(-(\mathbb{I}_s \|e_v\|_1 + (1-\mathbb{I}_s)\|e_v\|_2^2)/\sigma_v) \cdot \cos_+(\Delta\psi)$ | `2.5` | `2.5` | G1 Adapt | $\sigma_v = 0.25$, $v_s = 0.2\text{ m/s}$; `use_heading_gate = True` on obstacles (`False` on `Flat`) |
| `ang_vel_tracking` | $\exp(-(\omega_z - \omega_z^{\text{cmd}})^2/\sigma_\omega)$ | `1.5` | `2.5` | G1 Adapt | $\sigma_\omega = 0.25$; matched to `lin_vel_tracking` against sharp-turn pad avoidance |
| `orientation` | $\exp(-\|r_{xy}^{\text{grav}}\|_2^2 / 0.05)$ | `1.0` | `1.0` | G1 Adapt | Smooth L2 pelvis tilt (`sigma = 0.05`); permits natural `6–10°` forward lean on `stairs_up` |
| `torso_orientation` | $\exp(-(\|r_{xy}^{\text{grav, torso}}\|_2^2 + q_{\text{waist\_yaw}}^2)/0.05)$ | — | `1.0` | G1 Add | Stabilizes G1 3-DoF waist & torso-mounted depth camera (`RPL-mjlab`) |
| `feet_contact` | $\mathbb{I}_{\text{stand}}\mathbb{I}_{\text{both}} + (1 - \mathbb{I}_{\text{stand}})\mathbb{I}_{\text{single}}^{0.2\text{s}}$ | `1.5` | `1.5` | G1 Adapt | $u_s = 0.1\text{ m/s}$, standing requires raw both-feet contact (`\|F_z\| > 1 N`, blocks 0-vel micro-stepping); moving uses 10-step (`0.2 s`) window, 2-step OR `contact_filt`, `max_stance_s = 1.2 s` (blocks 1-foot pivoting) |
| `feet_swing_clearance` | $\mathbb{I}_{\text{mov}}\mathbb{I}_{\text{single}}\mathbb{I}(v_{\text{prog}} \ge 0.2)\operatorname{clamp}((z^{\text{sole}} - \max(z^{\text{terr}}, z^{\text{stance}}))/h_{\text{eff}}, 0, 1) \cdot d_{\text{flat}}$ | — | `0.2` | G1 Add | Terrain-adaptive clearance: `h_eff = 0.08 m` uncapped (`d_flat = 1`) over rising obstacles (`> stance + 0.02 m`) and `0.05 m` uncapped on `gap`/`stairs_down`; on verified `flat` (`terrain_scan` `Δz < 4 cm`, no miss), trapezoidal decay `d_flat = clamp((0.14 - clearance)/0.04, 0, 1)` (`5–10 cm` full, linear decay to `0` at `14 cm`) |
| `flat_swing_height` | $\mathbb{I}_{\text{mov}}\mathbb{I}_{\text{single}}\mathbb{I}_{\text{flat}}\sum_f \mathbb{I}_{\text{swing}}^f \mathbb{I}_{\neg\text{obs}}^f [z^{\text{sole},f} - z^{\text{ref},f} - 0.11]_+$ | — | `-5.0` | G1 Add | Dense linear penalty for excessive flat-ground swing height `> 11 cm`; non-vanishing downward gradient while `0.0` on natural flat swings, in-place turns, standing, and all obstacles |
| `feet_y_distance` | $\exp(-10 |d_y^{\text{feet}} - 0.24|)$ | `0.1` | `0.5` | G1 Adapt | Target `0.27 -> 0.24 m`, weight `0.1 -> 0.5` to prevent feet drifting inward |
| `foothold_placement` | $\frac{1}{\Delta t}\sum_f I_{\text{conf}}^f \mathbb{I}(T_{\text{air}}^f \ge 0.20)\mathbb{I}_{\text{alt}}\,\gamma_{\text{climb}}\exp(-d_{xz}^f / s_{xz})$ (Eq. 23) | `2.0` | `0.25` (`dt`-comp.) | G1 Adapt | Scored on initial load-confirmed stance (`StanceFootholdTracker`: `-F_z >= 100 N`, `-F_z > 1.5 \|\|F_xy\|\|`, paused `T_air >= 0.20 s`), `s_xz = 0.04 m`, alternation gate, `forward_margin_max = 0.15 m`, `climb_bonus_scale = 3.0` on strict $z_{\text{lo}} < z_{\text{st}} < z_{\text{sole}}$ (`3.5 cm`, front-sole `z_sole`); `foothold_fcqr` (`-2.0`) in `CReF-G1-FCQR` |
| `foot_edge_contact` | $\sum_f \mathbb{I}(\|F_z^f\| > 5)\,\text{unsupported\_ratio}(\text{sole } 5{\times}3, z_{\text{sole}} - z_{\text{hit}} > 0.05)$ | — | `-3.0` | G1 Add | Dense stance overhang penalty (`fcqr_foothold_penalty`, `footprint_x_range = (-0.10, 0.10)`, `footprint_y_range = (-0.04, 0.04)`, `drop_only = True`: 15 rays under the real G1 sole; only terrain > 5 cm below the sole or ray misses count, rising risers ahead are ignored) paired with `foothold_placement` (omitted in `CReF-G1-FCQR`, whose `foothold_fcqr` keeps the circular `r = 0.12 m`, `|dz|` baseline) |
| `base_height` | $\exp(-((z^{\text{base}} - \bar{z}^{\text{supp}}) - h_{\text{tgt}})^2 / 0.02)$ (Eq. 5) | `0.8` | `0.8` | G1 Geom | 3-regime ankle target aligned with `pose`: `0.7492 m` when standing (`\|\|u_cmd\|\| < 0.1`, matching `STANDING_POSE_REF`), `0.72 m` on moving verified flat via `terrain_scan` (encouraging natural `20–28°` stance knee flexion), `0.70 m` on obstacles for crouch headroom; Gaussian `sigma = 0.02`, `\|F_z\| > 1 N`, zero-contact fallback `min(feet_z)` |
| `lin_vel_z` | $v_z^2$ | `-1.0` | `-0.4` (`2.5×` flat) | G1 Adapt | Terrain-adaptive via `terrain_scan`: `-1.0` on flat (`Δz < 4 cm`, no miss), `-0.4` on stairs/gaps/platforms |
| `ang_vel_xy` | $\|\omega_{xy}\|^2$ | `-0.05` | `-0.05` | Exact | Pelvis roll/pitch angular velocity |
| `torso_ang_vel_xy` | $\|\omega_{xy}^{\text{torso, body}}\|^2$ | — | `-0.2` | G1 Add | Torso roll/pitch angular velocity damping (`RPL-mjlab`) |
| `joint_vel` | $\|\dot{q}_{15}\|^2$ | `-1e-3` | `-3e-4` | G1 Adapt | 15 lower-body DoFs; relaxed globally (`flat_scale = 1.0`) so flat in-place turning and early swing exploration are not suppressed |
| `action_rate` | $\|a_t - a_{t-1}\|^2$ | `-0.01` | `-0.01` | Exact | First difference of raw policy actions |
| `action_smoothness` | $\|a_t - 2a_{t-1} + a_{t-2}\|^2$ | `-0.01` | `-0.01` | Exact | Second difference of raw policy actions |
| `feet_air_time` | $\frac{1}{\Delta t}\sum_f \mathbb{I}_{\text{first}}^f \cdot s_{\text{terr}} ([T_{\min} - T_{\text{air}}^f]_+ + w_{\text{over}}[T_{\text{air}}^f - T_{\max}]_+)$ | `-2.5` | `-0.75` (`dt`-comp.) | G1 Adapt | Terrain-adaptive two-sided deadband (`[0.40, 0.90] s`, `0.5×` over, `1.0×` on obstacles; `[0.28, 0.42] s`, `1.0×` over, `1.4×` on verified `flat`), `dt`-compensated impulse, 2-step OR `contact_filt`, `\|\|u_cmd\|\| >= 0.1` |
| `foot_slip` | $\sum_f \mathbb{I}(\|F^f\| > 5) (\|v_{xyz}^f\| + 0.20\|\omega_z^f\|)$ | `-0.2` | `-1.0` | G1 Adapt | 3D linear + yaw-spin foot speed during `> 5 N` contact; suppresses skating and 1-foot pivoting |
| `foot_impact_acc` | $\sum_f \mathbb{I}(\|F_z^f\| > 1) [\|\dot{v}_z^f\| - a_0]_+$ | `-0.5` | `-0.5` | MuJoCo | Contact-gated; $a_0 = 75.0\text{ m/s}^2$ (`≈ 1.5 m/s` at 50 Hz; already divides by `step_dt`) |
| `foot_impact_vel` | $\frac{1}{\Delta t}\sum_f \mathbb{I}_{\text{td}}^f [v_{\text{imp},z}^f - v_0]_+$ | `-1.5` | `-0.15` (`dt`-comp.) | MuJoCo | Contact-gated pre-impact `max(\|v_{z,t-1}\|, \|v_{z,t}\|)` as `dt`-compensated touchdown impulse, $v_0 = 0.6\text{ m/s}$ |
| `dof_pos_limits` | $\sum_j ([q_j^{\min} - q_j]_+ + [q_j - q_j^{\max}]_+)$ | `-10.0` | `-10.0` | Exact | Soft limits (`0.95` factor) on 15 lower-body DoFs |
| `dof_vel_limits` | $\sum_j [\|\dot{q}_j\| - \dot{q}_j^{\max}]_+$ | `-0.6` | `-0.6` | Exact | Velocity limits from `g1_model.json` on 15 DoFs |
| `hip_pos` | $\sum_{j \in \mathcal{J}_{\text{hip } x/z}} (q_j - q_j^0)^2$ | `-7.0` | `-1.5` | G1 Adapt | Hip roll & yaw deviation from `q0` (mild base for obstacles; reinforced on flat by `pose`) |
| `ankle_pos` | $\sum_{j \in \mathcal{J}_{\text{ank } x}} (q_j - q_j^0)^2$ | `-10.0` | `-2.0` | G1 Adapt | Ankle roll deviation from `q0` (reinforced on flat by `pose`) |
| `pose` | $1 - \exp\!\left(-\frac{1}{15}\sum_{j \in \mathcal{J}_{15}} \frac{(q_j - q_{m,j}^{\text{ref}})^2}{\sigma_{m,j}^2}\right)$ | — | `-2.0` | G1 Add | Bounded 3-mode lower-body posture cost (`VariablePosturePenalty`): `standing` (`\|\|u_cmd\|\| < 0.1`, `STANDING_POSE_REF = q0`, sagittal `hip_pitch/knee/ankle_pitch = 0.20`, non-sagittal `hip_roll/hip_yaw/ankle_roll/waist = 0.12`), `flat` (`is_flat`, `FLAT_WALK_POSE_REF` at `0.72 m`, `hip_pitch = 0.50`, `knee = 0.50`, `ankle_pitch = 0.25`, `hip_roll/yaw = 0.15`, `ankle_roll = 0.12`, `waist_yaw/rp = 0.15/0.10`), `rough` (`~is_flat`, `ROUGH_WALK_POSE_REF` at `0.70 m`, `1.50/1.50/1.00/0.50/0.40/0.30`, `hip_yaw = 0.22`); replaces `hip_yaw_straight` and pairs with `flat_gait_symmetry` |
| `flat_gait_symmetry` | $\frac{1}{\Delta t}\mathbb{I}_{\text{td}}\mathbb{I}_{\text{flat,straight}}\big([\Delta q_{\text{knee}} - 0.05]_+ + [\Delta q_{\text{hip,min/max}} - 0.05]_+ + [\Delta q_{\text{ank,min/max}} - 0.05]_+ + 2[\Delta T_{\text{air}} - 0.03]_+\big)$ | — | `-0.50` | G1 Add | `dt`-compensated touchdown symmetry penalty (`FlatGaitSymmetryPenalty`) on verified flat straight walking (`is_flat`, `vx >= 0.3`, `\|wz\| < 0.2`, `T_air >= 0.15 s`); paired with `pose` to prevent L/R stride asymmetry and straight-line yaw drift while staying `0.0` on standing, turns, and obstacles |
| `same_step` | $\frac{1}{\Delta t}\sum_f \mathbb{I}_{\text{conf}}^f \mathbb{I}_{\text{fwd}}\operatorname{clamp}((d_{\text{req}} - \Delta x_{\text{overtake}})/d_{\text{req}}, 0, 1)$ | — | `-0.50` (`dt`-comp.) | G1 Add | Settled-stance foothold penalty (`StanceFootholdTracker`): `d_req = 0.20 m` on climb-up same-elevation (`z_sole` `> 3.5 cm` climb & `< 3.5 cm` diff from stance, always active, with `> 3.5 cm` slip-down incremental re-check), else `0.12 m` when `\|wz_cmd\| < 0.3` (exempts sharp curved inner-foot steps) |
| `stumble` | $\mathbb{I}(\exists f : \|F_{xy}^f\| > 5 \|F_z^f\| \land \|F_{xy}^f\| > 1)$ | `-10.0` | `-10.0` | Exact | Includes `1 N` horizontal noise floor |

### Terrain-Aware Foothold Placement (`FootholdPlacementReward`, Sec. II.C, Eq. 17–23)
- **Windows**: `avg_pool2d` with `7 × 3` cells (`24 cm × 8 cm` center-to-center at `4 cm` stride vs. paper's `24 cm × 10 cm`), requiring full `min_points_per_window = 21` valid hits.
- **Center-based & stance-aware forward gating**: `mu_local_x >= x_base + min(0.5 * max(v_x_cmd, 0), 0.15) - 1e-4`, where `x_base = max(0, x_stance_local)` when the opposite foot is in contact (else `0.0`), preventing both `+0.12 m` Step `k+1` skipping and same-step (`Step k`) leaking while accommodating tread placement variation.
- **PCA & Acceptance (Eq. 17–21)**: Centered single-pass covariance with unbiased `n - 1` divisor and closed-form 3×3 symmetric eigensolver (`_sym_eigh_3x3_smallest`), $\rho = \sqrt{\max(\lambda_1, 0)}$. Criteria: $\rho < 0.015\text{ m}$, $|v_{1,z}| > 0.95$, $\mu_z > z_{\text{foot,liftoff}} - 0.55\text{ m}$.
- **Liftoff / Load-Confirmed Scoring (Eq. 22–23)**: Candidates are refreshed **only at liftoff** using 2-step OR `contact_filt` (`|F_z| > 5.0 N`); Eq. 22 distance and the `3.0×` `step_over_step_climb` bonus are evaluated on **initial load-confirmed stance** (`StanceFootholdTracker`: `-F_z >= 100 N`, `-F_z > 1.5 ||F_xy||`, paused `T_air >= 0.20 s`, front-sole `z_sole` for elevation comparison, ignoring slip-down re-confirmations) in the liftoff forward $x$-$z$ plane with `s_xz = 0.04 m`, forward-command gate `v_x_cmd >= 0.1 m/s`, left-right alternation gate (`td_foot != _last_td_foot`), and `1 / step_dt` compensation.
- **Playback Debug Viz**: Enabled when `play=True` (Viser `Debug Viz -> foothold_placement`); renders valid liftoff candidates (yellow) and the last `10` completed touchdowns (green = selected candidate, cyan/orange = actual left/right placement).

---

## 6. Policy Architecture, PPO, Playback & Evaluation (Eq. 6–16)

### CReF Actor & Asymmetric Critic (`src/cref_mjlab/rl/`)
All architecture equations (Eq. 6–16) match the paper verbatim; layer widths are paper-unspecified defaults:
- **Depth Tokenizer $\mathcal{T}_\theta$ (Eq. 6)**: `Conv2d(1→32, k=5, s=2, p=2) → Conv2d(32→64, k=3, s=2, p=1) → Conv2d(64→128, k=3, s=2, p=1)` (ELU) + learned 2D `pos_embed` (`[1, 48, 128]`) $\to 48 \times 128$ tokens (with exact temporal frame deduplication on unpadded steps during PPO updates).
- **Depth Compressor $\mathcal{C}_\psi$ & Velocity Estimator (Eq. 7)**: CNN `1→16→32→64` (ELU) + `AdaptiveAvgPool2d(2,2)` + `Linear(256, 32)` (ELU) $\to$ `LSTM(54+32=86, 128) → Linear(128, 3)` $\to \hat{v}_t$, detached (`detach_estimator=True`) before $\mathcal{P}_\phi$ and supervised with $\ell_2$ MSE (`vel_estimator_loss_coef = 1.0`).
- **Proprio Tokenizer $\mathcal{P}_\phi$ & Cross-Modal Attention (Eq. 8–11)**: MLP `57 → 128 → 128` (ELU); 4-head `MultiheadAttention(embed_dim=128, num_heads=4, bias=False)` with `q = LN(e_p)`, `k = v = LN(Z_t)` $\to x_t = [e_t^p; \bar{e}_t^d] \in \mathbb{R}^{256}$.
- **GRF (Eq. 12–14)**: `LN(256) → Linear(256, 256) → ELU → Linear(256, 512)` $\to c_t, g_t \in \mathbb{R}^{256}$, $f_t = x_t + c_t \odot \sigma(g_t)$.
- **Recurrent Fusion & Highway Gate (Eq. 15–16)**: `GRU(256, 256) → Linear(256, 256, bias=False)` $\to z_t^{\text{rec}}$; `Linear(512, 256) + Sigmoid` $\to \beta_t$; $y_t = \beta_t \odot z_t^{\text{rec}} + (1 - \beta_t) \odot f_t$.
- **Policy Head, Aux. Terrain Recon & Critic**: Actor MLP `[512, 256, 128] → 15` (ELU) + diagonal scalar `GaussianDistribution(init_std=1.0)`. Training-only auxiliary `terrain_recon_head` (`256 → 256 → 187`, ELU, `terrain_recon_loss_coef = 0.5`, omitted in rollout/ONNX) predicts `priv_terrain_scan` from `y_t`. Critic `MLPModel` `[512, 256, 128] → 1` (ELU) on `244`-d `critic` obs (`obs_normalization=True`).
- **Dual-Recurrent Packing**: `CReFActorModel.get_hidden_state()` returns `(h_gru, h_est, c_est)` — a 3-tuple of `(1, B, H)` tensors handled natively by `rsl-rl` 5.5.2 `RolloutStorage`.

### PPO, Multi-GPU & Playback
- **`CReFPPO`**: `num_steps_per_env = 24`, `num_learning_epochs = 5`, `num_mini_batches = 4`, `learning_rate = 1e-3` (adaptive, `desired_kl = 0.02`, `min_learning_rate = 5e-5`), `gamma = 0.99`, `lam = 0.95`, `clip_param = 0.2`, `entropy_coef = 0.002`, `value_loss_coef = 1.0`, `use_clipped_value_loss = True`, `max_grad_norm = 1.0`, `max_iterations = 20000`, `save_interval = 200`, fused CUDA Adam.
- **Mixed Precision**: `use_mixed_precision = True` runs the actor visual/multimodal/recurrent backbone in BF16 autocast while keeping `policy_mlp`, `critic`, `GaussianDistribution`, KL, ratio, and all losses in FP32.
- **Multi-GPU (`torchrunx` + NCCL)**: `--env.scene.num-envs` is per GPU. `CReFPPO` uses zero-copy NHWC flattening for `channels_last` Conv2d weights/grads during collectives; `CReFOnPolicyRunner.load()` maps resumed checkpoints directly onto each rank's device.
- **Checkpoints & Play (`play=True`)**: All variants log under `experiment_name = "cref_g1"` with variant-scoped `load_run = ".*_{run_name}$"`. `CReFOnPolicyRunner.load()` supports full and actor-only playback checkpoints and resets hidden states + depth caches on load/hot-swap. `play=True` sets `num_envs = 1`, `episode_length_s = 1e9`, `num_rows = 4` (`num_cols = len(sub_terrains)`), disables proprio noise/`push_robot`/`out_of_terrain_bounds`/curriculum, enables `randomize_terrain` (on generated terrains) and `foothold_placement` debug viz, and configures Viser to track `robot/torso_link` (`reward_bar_max_terms = 25`).
- **Evaluation (`eval_utils.py`)**: Aligns `reset_base` to `+X` (`yaw = 0`, `y ∈ [-0.3, 0.3] m`) with fixed forward commands on linear tracks and captures pre-reset traversal displacement for `scripts/eval_traversal.py`, `analyze_footholds.py`, and `analyze_highway_gate.py`.

---

## 7. MuJoCo Sim2Sim (`src/cref_mjlab/sim2sim/`)

- **Architecture**: Standalone two-process MuJoCo runner (`./sim2sim-env.sh sim` + `./sim2sim-env.sh policy`) communicating via Unitree SDK2 loopback DDS (`rt/lowstate`, `rt/lowcmd`, `rt/wirelesscontroller`, domain `0`, `lo`) and read-only POSIX shared memory (`depth_img_shm`, `[1, 1, 48, 64]` float32) — no `holosoma` dependency.
- **1-to-1 Training Parity**: `SIMULATE_DT = 0.005 s` (200 Hz), `VIEWER_DT = 0.02 s` (50 Hz). Robot MJCF (`assets/sim2sim/g1_29dof_cref.xml`) is generated directly from `build_g1_sim2sim_spec()` / `build_g1_spec()` so masses, inertias, armatures, all 33 collision primitives, 4 contact excludes, 29 motor effort limits, and `cam_front_depth` (`50°` pitch, `69°` fovy, `64 × 48` @ `20 Hz`, `clip [0.1, 3.0] / 3.0 - 0.5`) match training exactly.
- **Course (`scene_g1_29dof_cref_terrains.xml`)**: Spawns on flat ground at `(0, 0, 0.80)` facing `+X` with a straight-line course along `Y = 0`: ascending stairs (`5 × 0.15 m` riser, `0.30 m` tread) $\to$ gaps (`0.35 m`, `0.50 m` at `z = 0.75 m`) $\to$ descending stairs (`5 × 0.15 m`) $\to$ raised platforms (`0.25 m`, `0.35 m`, `2.0 m` apart).
- **Export & Validation**: Export `.pt` checkpoints via `scripts/export_onnx.py` and run headless closed-loop checks via `scripts/check_sim2sim.py`, or run full-course straight-line centerline traversal (`y = 0`, auto-exporting `.pt` if needed, with optional `--record` MP4 and `--viewer` preserving the 3D camera frustum and top-right depth/velocity overlay) via `scripts/sim2sim_auto_course.py`.
