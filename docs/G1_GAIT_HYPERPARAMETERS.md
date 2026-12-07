# Unitree G1 Gait-Shaping Hyperparameters & Stability Guardrails

This document records the **G1-calibrated reward, command, and PPO adaptations** relative to CReF Table I (AGIBOT X2 Ultra, `docs/2603.29452v1.pdf`), together with the **stability bounds** that must be preserved when tuning rewards or commands. For the full task configuration and unchanged terms, see [RL_TASK_SETUP.md](RL_TASK_SETUP.md).

---

## 1. Mandatory Stability Bounds & Exploit Guardrails

Verify all four invariants before editing any reward weight, kernel, or command parameter:

1. **Anti-Farming Bound ($w_{\text{fh}} < 0.45\,|w_{\text{air}}|$)**:
   - Rapid flat-ground touchdowns at short air time $T_{\text{air}}$ pay `foothold_placement` ($+w_{\text{fh}}$) while incurring `feet_air_time` ($w_{\text{air}}(0.5 - T_{\text{air}})$). Keeping $w_{\text{fh}} < 0.45\,|w_{\text{air}}|$ (currently $3.0 < 0.45 \times 8.0 = 3.6$) ensures micro-shuffling cannot net positive reward.
   - *Empirical failure mode*: Raising `w_fh = 6.0` (`s_xz = 0.03 m`) broke this bound, inflating `foothold_placement` `55×` at iter 500 and rewarding `180°` whip-turns on the `2 m` central pad (`error_vel_yaw = 2.30 rad/s`, `out_of_terrain_bounds = 0.0`).
2. **Contact-Filter Consistency**:
   - `FeetContactReward`, `FeetAirTimeReward`, and `FeetSwingClearanceReward` must all use the identical **2-step OR `contact_filt`** (`|F_z| > 1.0 N`). Mixing unfiltered contact with 2-step OR contact creates a zero-penalty 1-step micro-unload exploit.
3. **Anti-Flamingo (One-Leg Hovering) Guard**:
   - `FeetAirTimeReward` must award **zero bonus** for $T_{\text{air}} > 0.5\text{ s}$ (two-sided deadband `[0.5, 0.9] s`), and `FeetSwingClearanceReward` must gate on swing progress $\max(v_{\text{fwd}}, v_{\text{up}}) \ge 0.2\text{ m/s}$ so hovering one leg in place cannot farm clearance reward.
4. **Anti-Circling / Pad-Avoidance Guard**:
   - Because `lin_vel_tracking` is body-frame and `ang_vel_tracking` saturates at `0`, obstacle traversal must remain strictly more rewarding than turning `90°–180°` to stay on the central flat pad. Current setup enforces `ang_vel_tracking = 2.5` (matching `lin_vel_tracking`), `heading_control_stiffness = 1.0`, and `ang_vel_z ∈ [-1.0, 1.0] rad/s` so wrong-heading avoidance drops `ang_vel_tracking` to `~1.8%`.

---

## 2. Paper Table I vs. G1-Calibrated Deltas

| Parameter / Reward | Paper Table I (X2) | G1-Calibrated Value | Rationale |
| :--- | :---: | :---: | :--- |
| `ang_vel_tracking` | `1.5` | **`2.5`** | Matches `lin_vel_tracking = 2.5` (with `stiffness = 1.0`, `ang_vel_z ∈ [-1, 1]`) so sharp-turn pad avoidance is strictly worse than crossing obstacles. |
| `feet_air_time` | `-2.5`, `(0.5 - T_air)` | **`-8.0`**, `[0.5 - T_air]_+ + 0.5[T_air - 0.9]_+` | Prevents shuffling (`< 0.5 s`) and flamingo hovering while permitting `0.75–0.9 s` gap/platform strides. |
| `foothold_placement` | `2.0` (`s_xz` unspec.) | **`3.0`**, `s_xz = 0.05 m`, center + stance-aware gating (`forward_margin_max = 0.20 m`) | Respects $w_{\text{fh}} < 0.45\,|w_{\text{air}}|$; center + stance gating fixes `+0.12 m` Step `k+1` skipping and same-step (`Step k`) leaking. |
| `lin_vel_z` | `-1.0` | **`-0.4`** | Cuts quadratic vertical-velocity penalty (`#2` penalty in 20k logs) for continuous step-over-step stair climbing. |
| `feet_swing_clearance` | *(Not in Table I)* | **`+0.5`** (`h = 0.10 m`, `x ∈ [-0.08, 0.20] m`, `v_prog >= 0.2 m/s`) | Non-negative terrain-relative single-support clearance; rewards lifting over `20–40 cm` obstacles without allowing stationary hovering. |
| `foot_impact_acc` | `-0.5` (`a_0` unspec.) | **`-0.5`**, **`a_0 = 75.0 m/s²`** | Contact-gated; accounts for `50 Hz` finite-difference scaling (`≈ 1.5 m/s` touchdown) so step-downs are not over-penalized. |
| `foot_impact_vel` | `-1.5` (`v_0` unspec.) | **`-1.5`**, **`v_0 = 1.0 m/s`** | Contact-gated pre-impact `max(|v_{z,t-1}|, |v_{z,t}|)`; permits normal `20–40 cm` step-down landings. |
| `hip_pos` / `ankle_pos` | `-7.0` / `-10.0` | **`-1.5`** / **`-2.0`** | Matches G1 RL norms (`unitree_rl_gym`), unlocking `hip_roll`/`hip_yaw` and `ankle_roll` for lateral and turning steps. |
| `joint_vel` | `-1e-3` | **`-3e-4`** | Cuts the `#1` swing-suppressing penalty (`-0.20/s -> ~-0.06/s`) so high knee/hip flexion is not penalized harder than shuffling. |
| `PPO entropy_coef` | *(Unspecified)* | **`0.002`** | Prevents `Policy/mean_std` from stalling at `0.41–0.50` on obstacle returns (as occurred at `0.01` and `0.005`), cutting yaw/action jitter. |
| Terrain command & spawn | *(Unspecified)* | `lin_vel_x = (0.4, 1.0)`, tile-axis heading `±15°`, `0.6 m` back-offset | Eliminates low-speed stalling, oblique `1.41×` corner gaps, mid-turn arrivals, and `0.4 m` standing-start run-ups. |

---

## 3. Custom G1 Reward Formulations (`src/cref_mjlab/mdp/rewards.py`)

$$r_{\text{clearance}} = \mathbb{I}\!\left(\|u^{\text{cmd}}\|_2 \ge u_s\right) \cdot \mathbb{I}\!\left(\sum_{f \in \{L,R\}} c_{\text{filt}}^f = 1\right) \cdot \mathbb{I}\!\left(\max(v_{\text{fwd}}^{\text{swing}}, v_z^{\text{swing}}) \ge 0.2\text{ m/s}\right) \cdot \frac{\operatorname{clamp}\!\left(z^{\text{sole}} - \max_{k \in \mathcal{W}} z_k^{\text{terr}},\; 0,\; h_{\text{target}}\right)}{h_{\text{target}}}$$

$$r_{\text{air}} = \sum_{f \in \{L,R\}} \mathbb{I}_{\text{first}}^f \cdot \mathbb{I}_{\text{moving}} \cdot \Big([0.5 - T_{\text{air}}^f]_+ + 0.5\,[T_{\text{air}}^f - 0.9]_+\Big), \qquad w_{\text{air}} = -8.0$$

- `r_clearance` evaluates sole height (`left/right_foot_center` site) above the highest terrain hit in `foot_pointcloud` rays `x ∈ [-0.08, +0.20] m` (misses treated as $-\infty$), returning `0.0` during standing, double-support, two-foot flight, stationary hovering, or when below the obstacle lip ahead.

---

## 4. Empirical Findings Summary

- **Verbatim X2 Table I on G1 (`CReF-G1-Flat`, iter 5k)**: Collapsed to `4.3–7.1 steps/s` micro-shuffling (`0.9–4.6 cm` lift, `0.048–0.137 s` air time). Under `dt = 0.02 s`, `feet_air_time = -2.5` gave only `+0.15/s` gradient, overpowered by `joint_vel = -1e-3` (`-0.20/s`), `hip_pos = -7.0`, and `ankle_pos = -10.0`.
- **Aggressive `20×–50×` sparse scaling (`feet_air_time = -50`, `foothold = +20`)**: Negative result — early penalties overwhelmed positive rewards (`Mean reward = -7.95`, `3×` value loss, episode length stalled at `67.6` steps).
- **Initial G1 calibration (`2026-12-03_17-36-41_full`, iter 5k)**: Unlocked leg lifting (`12.5–14.9 cm`, `2.8–2.95 Hz`, `1.7–2.1 cm` median foothold error) and obstacle climbing, but exposed uncapped `T_air` flamingo hovering and `entropy_coef = 0.005` stalling `mean_std = 0.408`.
- **Obstacle-conflict alignment (`2026-12-04_22-31-58_full`, iter 20k)**: Tile-axis commands/spawn, `a_0 = 75`, `v_0 = 1.0`, `max_air_time_s = 0.9 s`, terrain-relative clearance, and `entropy_coef = 0.002` reached `platform: 7.36`, `stairs_up: 6.08`, `stairs_down: 6.00`, `gap: 5.92` (`mean_std = 0.184`). Subsequent analysis fixed ray-level foothold gating (switching to center-based stance-aware gating) and restored `w_fh = 3.0` + `ang_vel_tracking = 2.5` after the `w_fh = 6.0` pad-bounce regression.

---

## 5. Validation Protocol & Pass Criteria

1. **Local checks**: `uv run ruff check src tests scripts` and targeted `uv run pytest -v tests/<affected>.py` (plus bounded smoke test when modifying training config).
2. **Flat-terrain diagnostic (`CReF-G1-Flat`, 3k–5k iters)**:
   - `Train/mean_episode_length` $\approx 950\text{–}1000$ by iter `~500`, `Loss/value < 0.05`, smooth `Policy/mean_std` convergence.
   - Controlled rollouts: step frequency **`2.0–2.8 steps/s`**, air time **`0.25–0.45 s`**, peak foot lift **`≥ 8–12 cm`**, single-support duty **`≥ 50–75%`**, forward foothold error **`< 5 cm`**.
3. **Full-terrain (`CReF-G1-Full`)**: Steady curriculum progression across all 4 obstacle columns (`stairs_up`, `stairs_down`, `gap`, `platform`) and Table II / Fig. 4 evaluation benchmarks.
