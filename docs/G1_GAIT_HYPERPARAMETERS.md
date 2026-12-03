# Unitree G1 Gait-Shaping Hyperparameter Adaptations

This document records the **G1-calibrated gait reward hyperparameters** introduced on top of CReF Table I (`docs/2603.29452v1.pdf`) to eliminate high-frequency micro-shuffling (`4.3–7.1 steps/s`, `0.9–4.6 cm` foot lift) and enable reliable leg lifting and foothold tracking on the **Unitree G1** in MJLab.

All CReF neural architecture modules (Eq. 6–16), observations (Eq. 1–3), foothold PCA/window geometry (Eq. 17–23 with full `21`-point `7×3` windows, `s_xz = 0.05 m`, and forward-command gating `v_x_cmd >= 0.1 m/s`), PPO hyperparameters, and aligned terrain curriculum (`0.02 m` starting stair/platform heights, `max_init_terrain_level = 0`) remain unchanged.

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

---

## 2. Hyperparameter Summary (Paper Table I vs. G1-Calibrated Setup)

Implemented in [rewards.py](../src/cref_mjlab/mdp/rewards.py) and [g1_cref_env_cfg.py](../src/cref_mjlab/tasks/g1_cref_env_cfg.py):

| Reward Term | Paper Table I (AGIBOT X2) | G1-Calibrated Value | Classification | Rationale |
| :--- | :---: | :---: | :--- | :--- |
| `feet_air_time` | `-2.5` | **`-8.0`** | Weight Adaptation | Matches van Marum et al. [3]'s proven `~5–6×` ratio to `feet_contact` (`1.5`) while staying safely below the `-50.0` early-fall trap. Expression $\sum_f I_{\text{first}}^f (0.5 - T_{\text{air}}^f)$ is unchanged. |
| `foothold_placement` | `2.0` (`s_xz` unspec.) | **`3.0`** (**`s_xz = 0.05 m`** kept) | Weight Adaptation | Modestly increases touchdown precision pull while strictly maintaining $w_{\text{fh}} = 3.0 < 0.45\,|w_{\text{air}}| = 3.6$ so rapid shuffling can never earn net-positive touchdown reward. `s_xz = 0.05 m` is preserved for tight stair tread alignment (Fig. 4 MAD `1.4–1.5 cm`). |
| `feet_swing_clearance` | *(Not in Table I)* | **`+0.5`** (`h_target = 0.10 m`) | G1 Dense Addition | Non-negative single-support clearance reward (formula below); gives smooth per-step leg-lifting gradient across forward, lateral, turning, and stair/platform traversal without jumping or early-fall exploits. |
| `hip_pos` | `-7.0` | **`-1.5`** | Weight Adaptation | Aligns with standard Unitree G1 RL norms (`unitree_rl_gym`: `-1.0`), unlocking `hip_roll` for lateral steps and `hip_yaw` for turning pivots while discouraging leg splay. |
| `ankle_pos` | `-10.0` | **`-2.0`** | Weight Adaptation | Unblocks ankle-roll compliance during single-support weight shift and lateral movement. |
| `joint_vel` | `-1e-3` | **`-3e-4`** | Weight Adaptation | Reduces the `#1` swing-suppressing penalty (`-0.20/s` $\to$ `~-0.06/s`) so knee/hip flexion for `10+ cm` lift is not penalized harder than shuffling. |

### Unchanged Terms (Preserved Verbatim)
- `lin_vel_tracking = 2.5`, `ang_vel_tracking = 1.5`, `orientation = 1.0`, `torso_orientation = 1.0`, `feet_contact = 1.5` (`window_s = 0.20 s`, 2-step OR `contact_filt`), `feet_y_distance = 0.1`, `base_height = 0.8` (`0.75 m`), `lin_vel_z = -1.0`, `ang_vel_xy = -0.05`, `torso_ang_vel_xy = -0.2`, `action_rate = -0.01`, `action_smoothness = -0.01`, `foot_slip = -0.2`, `foot_impact_acc = -0.5`, `foot_impact_vel = -1.5`, `dof_pos_limits = -10.0`, `dof_vel_limits = -0.6`, `stumble = -10.0`.
- Foothold extraction parameters: `window_x_steps = 7`, `window_y_steps = 3`, `min_points_per_window = 21`, `r_th = 0.015`, `eta_th = 0.95`, `recess_margin = 0.45`, `s_xz = 0.05`, `min_cmd_speed = 0.1` (`v_x_cmd >= 0.1`).

---

## 3. `FeetSwingClearanceReward` Formulation

Defined in [rewards.py](../src/cref_mjlab/mdp/rewards.py) (`FeetSwingClearanceReward`):

$$r_{\text{clearance}} = \mathbb{I}\!\left(\|u^{\text{cmd}}\|_2 \ge u_s\right) \cdot \mathbb{I}\!\left(\sum_{f \in \{L,R\}} c_{\text{filt}}^f = 1\right) \cdot \frac{\operatorname{clamp}\!\left(z^{\text{swing}} - z^{\text{stance}},\; 0,\; h_{\text{target}}\right)}{h_{\text{target}}}$$

Key properties:
- **Contact-filter consistent**: uses the exact same 2-step OR `contact_filt` (`|F_z| > 1.0 N`) as `FeetContactReward` and `FeetAirTimeReward`.
- **Exploit-free**: returns `0.0` during standing (`||u_cmd|| < 0.1`), double-support (`sum = 2`), two-foot flight/jumping (`sum = 0`), and descending swing below the stance foot (`z_swing < z_stance`).
- **Strictly non-negative**: `∈ [0, 1]`, avoiding any early-training negative-reward fall trap.
- **Terrain-invariant**: measures height relative to the grounded stance foot (`z_stance`), matching CReF Eq. (5) and working seamlessly on flat ground, stairs, gaps, and platforms.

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
