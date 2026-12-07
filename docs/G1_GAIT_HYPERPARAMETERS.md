# Unitree G1 Gait-Shaping Hyperparameter Adaptations

This document records the **G1-calibrated gait reward hyperparameters** introduced on top of CReF Table I (`docs/2603.29452v1.pdf`) to eliminate high-frequency micro-shuffling (`4.3–7.1 steps/s`, `0.9–4.6 cm` foot lift) and enable reliable leg lifting and foothold tracking on the **Unitree G1** in MJLab.

All CReF neural architecture modules (Eq. 6–16), observations (Eq. 1–3), foothold PCA/window geometry (Eq. 17–23 with full `21`-point `7×3` windows, `s_xz = 0.05 m`, and forward-command gating `v_x_cmd >= 0.1 m/s`), and aligned terrain curriculum (`0.02 m` starting stair/platform heights, `max_init_terrain_level = 0`, `2.0 m` central spawn pad) remain unchanged.

---

## 1. Empirical Motivation

### Baseline Diagnosis (`CReF-G1-Flat`, iter 5,000 under verbatim X2 Table I weights)
Controlled deterministic rollouts across 9 command regimes (`stand`, linear `0.3/0.6/0.9 m/s`, `walk_turn`, in-place turns `±0.3/±0.5 rad/s`, and `sidewalk`) revealed why verbatim AGIBOT X2 Ultra Table I weights failed to produce a `~2 steps/s` high-lift gait on Unitree G1:

- **High step frequency & tiny lift**: Linear walking ran at `4.3–4.5 steps/s` (`0.065–0.137 s` air time, `2.1–4.6 cm` foot lift); in-place turning and lateral walking collapsed to **`6.0–7.1 steps/s`** (`0.048–0.055 s` air time, **`0.9–1.2 cm` lift**, `80–83%` double-support).
- **Sparse vs. dense reward imbalance**: Under `scale_rewards_by_dt = True` (`dt = 0.02 s`), `feet_air_time` at `w = -2.5` offered only **`+0.15/s`** total gradient from `7 Hz` shuffling to a `2.2 Hz` natural walk — overpowered by `joint_vel = -1e-3` (`-0.20/s`, `#1` penalty), `hip_pos = -7.0` (`hip_roll` + `hip_yaw`, penalizing a `15°` lateral/pivot step by `-0.47 to -0.94/s`), `ankle_pos = -10.0`, and zero explicit foot-clearance shaping.
- **Full-terrain impact**: Because baseline foot lift (`2–3 cm`) was below Level-0 risers, `stairs_up` and `platform` failed under `stumble = -10.0`, while `stairs_down` and small gaps were passed via shuffling.

### Negative Result on Aggressive `20×–50×` Sparse Scaling
A bounded 149-iteration local probe testing `feet_air_time = -50.0` (`20×`) and `foothold_placement = +20.0` (`10×`) demonstrated why aggressive sparse scaling is **not** viable without `only_positive_rewards`:
- Early `feet_air_time` (`-0.19`) exceeded all positive rewards combined (`+0.18`), dragging `Mean reward` to `-7.95` and inflating `Mean value loss` nearly 3× (`0.96` vs. `0.35`).
- `Mean episode length` stalled at **`67.6` steps** through iteration 149 (early-fall / step-avoidance trap) versus `145.4` by iteration 100 (`955.7` by iteration 250) in baseline training.

### Refinement from `2026-12-03_17-36-41_full` (`model_5000.pt`, iter 5,000)
Training full terrain with the initial G1 calibration unlocked leg lifting and obstacle climbing (`stairs_up`: `0.02 → 2.08`, `platform`: `0.04 → 3.02`, `gap`: `0.006 → 1.44`, forward walking `2.8–2.95 Hz`, `12.5–14.9 cm` lift, and `1.7–2.1 cm` median foothold error), but exposed two concrete exploits verified by deterministic vs. stochastic rollouts:
- **One-leg hesitation ("flamingo exploit")**: Without an air-time cap, `feet_swing_clearance` (`+0.5/s`) paid indefinitely while hovering one leg, and uncapped `feet_air_time` (`-8.0 * (0.5 - T_air)`) awarded a **positive bonus** for `T_air > 0.5 s` (`24–43%` of swings `> 0.5 s` on `stand`, `lin_slow`, `turn_pos`, `turn_neg`, and `sidewalk`; `14–22.5%` of single-support time hovering `> 0.5 s` on `platform`/`turn_neg`).
- **Flat-pad circling & stuck action noise (`Policy/mean_std = 0.408`)**: On obstacle terrain, `entropy_coef = 0.005` stalled `Policy/mean_std` at `0.408` across iterations 250–5,000, doubling training-time yaw error (`|e_wz|: 0.48 → 0.93–1.00 rad/s`), cutting `gap` survival (`93.8% → 81.2%`), and encouraging a `+0.21 rad/s` left-turn bias (`ang_vel_tracking = 0.428 / 1.50`, `44–50%` circling inside `r < 1 m` on `gap`/`platform`).

### Obstacle-Traversal Conflict Resolution (Command, Spawn, and Reward Alignment)
Auditing the post-refinement obstacle-training setup exposed six structural conflicts that prevented high leg lift (`20–40 cm`) and long strides (`0.75 m` gaps) from emerging during terrain curriculum training:
- **Oblique crossing & mid-turn arrival**: Random headings `[-π, π]` on concentric square rings made gaps effectively `w / cos θ` wide (up to `1.06 m` for a `0.75 m` gap) and brought robots to the first obstacle mid-turn; random `±0.6 m` spawn left as little as `0.4 m` of run-up from a standing start. Replaced on obstacle tasks with `CReFTerrainVelocityCommand` (`lin_vel_x = (0.4, 1.0)`, episode tile-axis heading locked to spawn yaw with `±15°` mid-episode jitter) and `reset_root_state_tile_axis` (`0.6 m` back-offset for `1.4–1.6 m` run-up), allowing `ang_vel_tracking` to return to paper Table I (`1.5`).
- **`foot_impact_acc` 50 Hz finite-difference amplification**: Because MuJoCo resolves contact impulses within physics substeps, a touchdown at vertical speed `v` reads as `|v̇_z| ≈ v / 0.02 s`. Setting `a_0 = 25 m/s²` effectively capped landing speed at `0.5 m/s` with slope `0.5 × 50 = 25` per `m/s` (`~17×` stronger than `foot_impact_vel` at `1.5`), heavily penalizing `20 cm` stair descents and gap landings. Recalibrated `a_0 = 75.0 m/s²` (`≈ 1.5 m/s` at `50 Hz`) and `v_0 = 1.0 m/s` (both unspecified in the paper).
- **Air-time ceiling blocking gap strides**: Capping `feet_air_time` at `max_air_time_s = 0.6 s` penalized the `0.75–0.9 s` swing required to cross `0.75 m` gaps at `0.4–0.7 m/s`; raised the deadband ceiling to `0.9 s`.
- **Stance-relative clearance ceiling below stair risers**: Measuring `feet_swing_clearance` against `z_stance` with a `10 cm` cap gave zero gradient to lift above `20 cm` risers or `40 cm` platforms, and cutting off at `0.5 s` conflicted with gap swings. Reworked to measure sole clearance above the highest terrain point under/ahead of the foot (`foot_pointcloud` window `x ∈ [-0.08, 0.20] m`), replacing the air-time cap with a progress-speed guard (`max(v_fwd, v_up) >= 0.2 m/s`) that still rejects stationary one-leg hovering.

### Foothold Gating & Stair-Gait Refinement (`2026-12-04_22-31-58_full`, `model_19999.pt`)
Full 20k-iteration training unlocked traversal across all four obstacle columns (`platform: 7.36`, `stairs_up: 6.08`, `stairs_down: 6.00`, `gap: 5.92`, `Policy/mean_std = 0.184`), but playback and TensorBoard diagnostics exposed two remaining defects:
- **Ray-level forward gating skipping Step `k+1` & step-to stair gait**: Applying `local_x >= 0.5 * v_x_cmd` to individual rays *before* forming `24 cm` (`7 × 3`) windows shifted the minimum candidate center by `+0.12 m`, wiping out Step `k+1` (`[+0.15, +0.45] m`) whenever both feet were on Step `k` and `v_x_cmd > 0.42 m/s`, while leaking Step `k` during alternating strides at `v_x_cmd ≈ 0.4 m/s`. Switched `extract_foothold_candidates` to **window-center** gating (`mu_local_x >= forward_min_x - forward_eps`) and made `forward_min_x` **stance-aware** (`max(0, x_stance_local) + min(0.5 * v_x_cmd, 0.20)`), so Step `k+1` is always selected from both-feet-on-Step-`k` and Step `k` is always excluded during alternating strides while preserving gap/platform takeoff setup steps.
- **Flat-pad bounce / sharp-turn exploit under `w_fh = 6.0` (`2026-12-07_14-33-56_full`, iter 8k)**: Temporarily raising `foothold_placement` to `6.0` (`s_xz = 0.03 m`) broke the anti-farming bound $w_{\text{fh}} < 0.45\,|w_{\text{air}}| = 3.6$, jumping `foothold_placement` `55×` at iter 500 (`0.0443` vs `0.0008`) and rewarding `180°` whip-turns on the `2 m` central pad (`error_vel_yaw = 2.30 rad/s`, `out_of_terrain_bounds = 0.0`, `Train/mean_reward = 140.4`). Restored `foothold_placement` to `w = 3.0`, `s_xz = 0.05 m` (keeping the center/stance gating fix and `lin_vel_z = -0.4`), raised `ang_vel_tracking` to `2.5`, and widened `CReFTerrainVelocityCommand` heading control to `stiffness = 1.0`, `ang_vel_z = (-1.0, 1.0)` so `90°–180°` wrong-heading avoidance drops `ang_vel_tracking` from `37%` to `1.8%`.

---

## 2. Hyperparameter Summary (Paper Table I vs. G1-Calibrated Setup)

Implemented in [rewards.py](../src/cref_mjlab/mdp/rewards.py), [commands.py](../src/cref_mjlab/mdp/commands.py), [events.py](../src/cref_mjlab/mdp/events.py), [g1_cref_env_cfg.py](../src/cref_mjlab/tasks/g1_cref_env_cfg.py), and [config.py](../src/cref_mjlab/rl/config.py):

| Parameter / Reward Term | Paper Table I (AGIBOT X2) | G1-Calibrated Value | Classification | Rationale |
| :--- | :---: | :---: | :--- | :--- |
| `ang_vel_tracking` | `1.5` | **`2.5`** | Weight Adaptation | Matches `lin_vel_tracking = 2.5` (with `heading_control_stiffness = 1.0`, `ang_vel_z ∈ [-1.0, 1.0]` on obstacles) so `90°–180°` sharp turns to stay on the flat pad are strictly worse than crossing obstacles. |
| `feet_air_time` | `-2.5`, `(0.5 - T_air)` | **`-8.0`**, `[0.5 - T_air]_+ + 0.5 [T_air - 0.9]_+` | Weight + Deadband Adaptation | Preserves shuffling prevention (`< 0.5 s`) and zero flamingo bonus while raising the overshoot ceiling to `0.9 s` so long gap/platform strides are not penalized. |
| `foothold_placement` | `2.0` (`s_xz` unspec.) | **`3.0`**, **`s_xz = 0.05 m`**, center + stance-aware gating (`forward_margin_max = 0.20 m`) | Weight + Gating Adaptation | Strictly preserves $w_{\text{fh}} = 3.0 < 0.45\,|w_{\text{air}}| = 3.6$ (blocking flat-pad step farming) while fixing `+0.12 m` Step `k+1` skipping and Step `k` step-to leaking across all terrains. |
| `lin_vel_z` | `-1.0` | **`-0.4`** | Weight Adaptation | Cuts quadratic vertical-velocity penalty (`-0.066/s`, `#2` penalty in 20k log) so continuous step-over-step stair climbing is not penalized 4× harder than slower step-to crawling. |
| `feet_swing_clearance` | *(Not in Table I)* | **`+0.5`** (`h_target = 0.10 m`, terrain-relative `x ∈ [-0.08, 0.20] m`, `v_prog >= 0.2 m/s`) | G1 Dense Addition | Non-negative single-support clearance above the terrain under/ahead of the swing foot; progress guard blocks hovering without cutting off long gap swings. |
| `foot_impact_acc` | `-0.5` (`a_0` unspec.) | **`-0.5`**, **`a_0 = 75.0 m/s²`** | Unspecified Threshold | Accounts for `50 Hz` finite-difference scaling (`≈ 1.5 m/s` touchdown) so step-downs and gap landings are not over-penalized. |
| `foot_impact_vel` | `-1.5` (`v_0` unspec.) | **`-1.5`**, **`v_0 = 1.0 m/s`** | Unspecified Threshold | Permits normal `20–40 cm` step-down landing speeds while still penalizing heavy stomping. |
| `hip_pos` | `-7.0` | **`-1.5`** | Weight Adaptation | Aligns with Unitree G1 RL norms (`unitree_rl_gym`: `-1.0`), unlocking `hip_roll` for lateral steps and `hip_yaw` for turning pivots. |
| `ankle_pos` | `-10.0` | **`-2.0`** | Weight Adaptation | Unblocks ankle-roll compliance during single-support weight shift and lateral movement. |
| `joint_vel` | `-1e-3` | **`-3e-4`** | Weight Adaptation | Reduces the `#1` swing-suppressing penalty (`-0.20/s` $\to$ `~-0.06/s`) so knee/hip flexion for high lift is not penalized harder than shuffling. |
| `PPO entropy_coef` | *(Unspecified)* | **`0.002`** *(was `0.005`)* | PPO Tuning | Prevents `Policy/mean_std` from stalling at `~0.41` on noisier obstacle returns, cutting stochastic yaw/action jitter. |
| Terrain command & spawn | *(Unspecified)* | **`lin_vel_x = (0.4, 1.0)`**, tile-axis heading `±15°`, `0.6 m` back-offset spawn | Unspecified Setting | Eliminates low-speed stalling, oblique `1.41×` corner gaps, mid-turn obstacle arrivals, and `0.4 m` standing-start run-ups. |

### Unchanged Terms (Preserved Verbatim)
- `lin_vel_tracking = 2.5`, `orientation = 1.0`, `torso_orientation = 1.0`, `feet_contact = 1.5` (`window_s = 0.20 s`, 2-step OR `contact_filt`), `feet_y_distance = 0.1`, `base_height = 0.8` (`0.75 m`), `ang_vel_xy = -0.05`, `torso_ang_vel_xy = -0.2`, `action_rate = -0.01`, `action_smoothness = -0.01`, `foot_slip = -0.2`, `dof_pos_limits = -10.0`, `dof_vel_limits = -0.6`, `stumble = -10.0`.
- Foothold extraction parameters: `window_x_steps = 7`, `window_y_steps = 3`, `min_points_per_window = 21`, `r_th = 0.015`, `eta_th = 0.95`, `recess_margin = 0.55`, `forward_eps = 1e-4`, `min_cmd_speed = 0.1` (`v_x_cmd >= 0.1`).

---

## 3. `FeetSwingClearanceReward` & `FeetAirTimeReward` Formulations

Defined in [rewards.py](../src/cref_mjlab/mdp/rewards.py):

$$r_{\text{clearance}} = \mathbb{I}\!\left(\|u^{\text{cmd}}\|_2 \ge u_s\right) \cdot \mathbb{I}\!\left(\sum_{f \in \{L,R\}} c_{\text{filt}}^f = 1\right) \cdot \mathbb{I}\!\left(\max(v_{\text{fwd}}^{\text{swing}}, v_z^{\text{swing}}) \ge 0.2\text{ m/s}\right) \cdot \frac{\operatorname{clamp}\!\left(z^{\text{sole}} - \max_{k \in \mathcal{W}} z_k^{\text{terr}},\; 0,\; h_{\text{target}}\right)}{h_{\text{target}}}$$

$$r_{\text{air}} = \sum_{f \in \{L,R\}} \mathbb{I}_{\text{first}}^f \cdot \mathbb{I}_{\text{moving}} \cdot \Big([0.5 - T_{\text{air}}^f]_+ + 0.5\,[T_{\text{air}}^f - 0.9]_+\Big), \qquad w_{\text{air}} = -8.0$$

Key properties:
- **Contact-filter consistent**: uses the exact same 2-step OR `contact_filt` (`|F_z| > 1.0 N`) as `FeetContactReward`.
- **Exploit-free & stride-friendly**: `r_clearance` returns `0.0` during standing (`||u_cmd|| < 0.1`), double-support (`sum = 2`), two-foot flight/jumping (`sum = 0`), stationary one-leg hovering (`max(v_fwd, v_up) < 0.2 m/s`), and when the sole is below the obstacle lip ahead; `r_air` awards zero bonus for `T_air > 0.5 s` while permitting long gap/platform strides up to `0.9 s`.
- **Terrain-aware**: evaluates sole height (`left/right_foot_center` site) above the highest terrain hit in `foot_pointcloud` rays spanning foot-frame `x ∈ [-0.08, +0.20] m` (ray misses treated as `-∞`), naturally rewarding lifting over `20 cm` stair risers and `40 cm` platform lips while reducing to plain ground clearance on flat ground.

---

## 4. Validation Protocol & Pass Criteria

1. **Unit & Smoke Verification (Local)**:
   - `uv run --no-sync ruff check src tests scripts`
   - `uv run --no-sync pytest -v` (verifies `FeetSwingClearanceReward` edge cases, reward weights, foothold full-window gating, Level-0 terrain geometry, and bounded PPO CUDA smoke test).
2. **Flat-Terrain Gait Diagnostic (`CReF-G1-Flat`, 3,000–5,000 iterations on training workstation)**:
   - Early stability: `Train/mean_episode_length` reaches `~950–1000` by iter `~500`, `Loss/value < 0.05`, smooth `Policy/mean_std` convergence.
   - Controlled 9-regime evaluation targets (`linear`, `walk_turn`, `turn_in_place`, `sidewalk`):
     - Step frequency: **`2.0–2.8 steps/s`** (down from `4.3–7.1 steps/s`).
     - Swing air time: **`0.25–0.45 s`** (up from `0.048–0.137 s`).
     - Peak foot lift: **`≥ 8–12 cm`** (up from `0.9–4.6 cm`).
     - Single-support duty (`1F%`): **`≥ 50–75%`** (up from `17–50%`).
     - Foothold touchdown error (`d_fh`): **`< 5 cm`** during forward walking (`vx = 0.3–0.9 m/s`).
3. **Full-Terrain Training (`CReF-G1-Full`)**:
   - Once flat-terrain criteria pass, train `CReF-G1-Full` and verify steady curriculum progression across all 4 obstacle columns (`stairs_up`, `stairs_down`, `gap`, `platform`) plus Table II / Fig. 4 evaluation benchmarks.
