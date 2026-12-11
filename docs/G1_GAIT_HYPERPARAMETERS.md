# Unitree G1 Gait-Shaping Hyperparameters & Stability Guardrails

This document records the **G1-calibrated reward, command, and PPO adaptations** relative to CReF Table I (AGIBOT X2 Ultra, `docs/2603.29452v1.pdf`), together with the **stability bounds** that must be preserved when tuning rewards or commands. For the full task configuration and unchanged terms, see [RL_TASK_SETUP.md](RL_TASK_SETUP.md).

---

## 1. Mandatory Stability Bounds & Exploit Guardrails

Verify all five invariants before editing any reward weight, kernel, or command parameter:

1. **Anti-Farming Rate-Monotonicity Bound ($w_{\text{fh}} < |w_{\text{air}}| \cdot T_0$) & Air-Time Gate**:
   - Event-based touchdown terms (`foothold_placement`, `feet_air_time`, `foot_impact_vel`) are `dt`-compensated (`1 / step_dt`) so their weights represent exact per-touchdown impulses under `scale_rewards_by_dt = True`. (`foot_impact_acc` already divides by `step_dt` internally and is not compensated.)
   - `foothold_placement` is gated on `T_air >= 0.20 s` and **left-right alternation** (`td_foot != _last_td_foot`, updated only on rewarded touchdowns) so neither sub-`0.20 s` micro-shuffling nor one-leg scooter/skating gaits can farm foothold reward. For `T_air in [0.20, T_0)`, keeping $w_{\text{fh}} < |w_{\text{air}}| \cdot T_0$ holds on **both** obstacles ($0.25 < 0.75 \times 0.40 = 0.30$) and verified flat terrain ($0.25 < (0.75 \times 1.4) \times 0.28 = 0.294$), guaranteeing that stepping faster than $T_0$ yields strictly lower reward per second than stepping at $T_0$.
   - *Empirical failure modes*: (1) Raising uncompensated `w_fh = 6.0` (`s_xz = 0.03 m`) without an air-time gate broke this bound, inflating `foothold_placement` `55×` and rewarding `180°` whip-turns on the `2 m` central pad. (2) Conversely, uncompensated `w_fh = 3.0` (`× 0.02 = 0.06/step`) yielded only `+0.057/s` (`0.8%` of total reward in `2026-12-07_17-09-58_full`), too weak to enforce alternating stair footholds or overcome crouch cost on `stairs_down`.
2. **Contact-Filter Consistency & Standing Double-Support**:
   - `FeetContactReward` (moving branch), `FeetAirTimeReward`, and `FeetSwingClearanceReward` must all use the identical **2-step OR `contact_filt`** (`|F_z| > 1.0 N`). Mixing unfiltered contact with 2-step OR contact creates a zero-penalty 1-step micro-unload exploit.
   - `FeetContactReward` (standing branch, `||u_cmd|| < 0.1`) requires **raw both-feet contact** (`raw_contact.sum(-1) == 2`) so lifting either foot during zero-velocity commands immediately forfeits `+1.5/s` instead of allowing zero-speed micro-stepping.
3. **Anti-Flamingo (One-Leg Hovering) Guard**:
   - `FeetAirTimeReward` must award **zero bonus** for $T_{\text{air}} > 0.4\text{ s}$ (two-sided deadband `[0.4, 0.9] s`), and `FeetSwingClearanceReward` must gate on swing progress $\max(v_{\text{fwd}}, v_{\text{up}}) \ge 0.2\text{ m/s}$ so hovering one leg in place cannot farm clearance reward.
4. **Anti-Circling / Pad-Avoidance & Anti-Stalling Guards**:
   - Because unconditional survival/posture rewards (`~+6.8/s`) can still outweigh risky obstacle traversal if stalling or turning away survives 20 s, obstacle tasks enforce: (a) **heading-gated `lin_vel_tracking`** (`* clamp(cos(heading_err), min=0)`), (b) `ang_vel_tracking = 2.5` (`stiffness = 1.0`, `ang_vel_z ∈ [-1, 1]`), (c) **`heading_deviation` failure termination** (`|Δψ| > 75°`), and (d) **`stalled` failure termination** (`< 0.35 m` net XY displacement over `3.5 s` while `||cmd_xy|| >= 0.3 m/s`).
5. **Push-Pull Edge Safety & Underfoot Geometry Supervision**:
   - `foothold_placement` (`+0.25`, `dt`-comp., `s_xz = 0.04 m`) pulls swing feet sharply toward tread/landing centers, while dense `foot_edge_contact` (`fcqr_foothold_penalty`, `-3.0`) penalizes overhanging stair/gap ledges on every stance step (`0.0` on flat ground and level 0–1 stairs). The penalty samples the **real G1 sole rectangle** (`x ∈ [-0.10, 0.10] m`, `y ∈ [-0.04, 0.04] m` about `foot_center`, 15 rays) and is **drop-only** (terrain `> 5 cm` below the sole or ray misses), so toe-near-riser placements on `stairs_up` are not penalized while heel/toe overhangs are; the old `r = 0.12 m` circle put 20 of 28 rays outside the `±0.036 m`-wide sole and penalized rising risers with `|dz|`.
   - Training-only auxiliary `terrain_recon_head` (`Loss/terrain_recon`, `coef = 0.5`, PIE/START style) predicts the 187-ray `priv_terrain_scan` from the recurrent fusion latent `y_t`, giving dense 3D underfoot supervision to `DepthTokenizer + CrossModalAttention + GRF + GRU` with zero inference/ONNX overhead.

---

## 2. Paper Table I vs. G1-Calibrated Deltas

| Parameter / Reward | Paper Table I (X2) | G1-Calibrated Value | Rationale |
| :--- | :---: | :---: | :--- |
| `lin_vel_tracking` | `2.5` (body-frame) | **`2.5`** + **`use_heading_gate=True`** on obstacles | Multiplies moving tracking by `clamp(cos(Δψ), 0)` so sharp-turn stair avoidance earns `0` velocity reward. |
| `ang_vel_tracking` | `1.5` | **`2.5`** | Matches `lin_vel_tracking = 2.5` (with `stiffness = 1.0`, `ang_vel_z ∈ [-1, 1]`) and paired with `heading_deviation` (`75°`) + `stalled` (`3.5 s / 0.35 m`) failure terminations. |
| `foot_edge_contact` | *(FCQR ablation only)* | **`-3.0`** (`fcqr_foothold_penalty`, sole rectangle `x ∈ [-0.10, 0.10]`, `y ∈ [-0.04, 0.04] m`, `drop_only`, `dz > 0.05 m`) | Dense stance overhang penalty paired with positive `foothold_placement` (push-pull edge safety on `stairs_down` and `gap`; `0.0` on flat ground and level 0–1 stairs). |
| `feet_air_time` | `-2.5`, `(0.5 - T_air)` | **`-0.75`** (`dt`-comp.), obstacle `[0.40, 0.90] s` (`0.5×` over), flat **`[0.28, 0.42] s`** (`1.0×` over, **`1.4×` scale**) | True per-touchdown impulse; obstacles keep `[0.40, 0.90] s` for wide gap strides, while verified flat terrain relaxes the floor to `0.28 s` (preserving `0.25 < 1.05 × 0.28 = 0.294`) so `0.4–1.0 m/s` flat walking retains natural `15–25%` double-support without `> 0.42 s` lingering swings. |
| `foothold_placement` | `2.0` (`s_xz` unspec.) | **`0.25`** (`dt`-comp.), `s_xz = 0.04 m`, `min_air_time_s = 0.20 s`, alternation gate, `forward_margin_max = 0.15 m`, **`climb_bonus_scale = 3.0`** | True per-touchdown impulse; `3.0×` bonus fires strictly on alternating three-level climbs ($z_{\text{own,prev}} < z_{\text{other,ref}} < z_{\text{td}}$, each $> 3.5\text{ cm}$, using last-touchdown heights), leaving flat/downstairs/gap/platform/same-step at `1.0×` ($w_{\text{fh}} < |w_{\text{air}}| T_0$). |
| `same_step` | *(Not in Table I)* | **`-0.50`** (`dt`-comp.), `min_overtake_m = 0.12 m`, `stair_min_overtake_m = 0.20 m` (`3.5 cm` climb-up same-elev) + **`climb_same_step` termination (`>= 3`)** | Touchdown penalty plus obstacle-only failure termination at `>= 3` climbing same-steps per episode; compares against the other foot's current stance or last landed foothold (`_last_td_pos`), blocking both 20 ms pre-touchdown hop-swap evasion and simultaneous bunny-hops while sparing flat/gap/downstairs/platforms. |
| `orientation` | `1.0`, `exp(-10 \|r_xy\|)` | **`1.0`**, Gaussian L2 **`exp(-\|r_xy\|^2 / 0.05)`** | Replaces sharp L1 cusp so natural `6–10°` forward lean during alternating `stairs_up` is not over-penalized while large tilts remain strongly penalized. |
| `base_height` | `0.8`, `exp(-10 \|h - 0.55\|)` | **`0.8`**, **`h_target = 0.70 m`** (ankle), Gaussian `exp(-(h - 0.70)^2 / 0.02)` | `0.75 m` was `0.7 cm` below G1 straight-leg lockout (`0.757 m`), preventing knee bend on `stairs_down` and wide gaps; `0.70 m` + L2 keeps crisp flat posture while allowing cheap transient `10–15 cm` crouches. |
| `lin_vel_z` | `-1.0` | **`-0.4`** (`2.5×` = **`-1.0`** on flat via `terrain_scan`) | Terrain-adaptive vertical-velocity penalty: keeps full `-1.0` on flat ground to suppress vertical bobbing while dropping to `-0.4` on stairs/gaps/platforms (`z_max - z_min >= 4 cm` or ray miss). |
| `flat_gait_symmetry` | *(Not in Table I)* | **`-0.50`** (`dt`-comp., `Δknee > 0.05 rad`, `Δhip_min/max > 0.05 rad`, `Δankle_min/max > 0.05 rad`, `Δair > 0.03 s`) | Flat straight-walking touchdown penalty matching left/right peak knee flexion, hip-pitch and **ankle-pitch** swing extrema (`0.5 * (Δmin + Δmax)` each; ankle added after one-sided toe-up swings in `2026-12-11_11-59-40_full`), and air time; clears swing memory on obstacles (`~is_flat`) or turns so stairs, gaps, platforms, and obstacle-exit steps are 100% exempt. |
| `feet_swing_clearance` | *(Not in Table I)* | **`+0.2`** (`h = 0.08 m` obstacle / `0.04 m` flat-gap-down, `flat` cap `0.10–0.14 m`, `x ∈ [-0.08, 0.35] m`, `v_prog >= 0.2 m/s`, `ref_z = max(terrain_z, stance_z)`) | Terrain-adaptive clearance: uncapped `8 cm` above rising obstacles (`0.35 m` look-ahead sees step $k+2$) and uncapped `4 cm` on `gap`/`stairs_down`; trapezoidal cap (`4–10 cm` full, decays to `0` at `14 cm`) on verified `flat` (`terrain_scan`). |
| `flat_swing_height` | *(Not in Table I)* | **`-5.0`** (`max_height_m = 0.11 m`, `is_flat & ~obstacle_ahead`) | Dense linear penalty for single-support swing sole height above `11 cm` on verified flat terrain; provides a non-vanishing downward gradient above `11 cm` (closing the zero-gradient plateau past `flat_decay_end_m`) while remaining `0.0` for natural `4–11 cm` flat swings, in-place turning lifts, standing, and all obstacles. |
| `feet_y_distance` | `0.1`, target `0.27 m` | **`0.5`**, target `0.24 m` | Strengthened `5×` so feet do not drift inward during walking or in-place turning. |
| `foot_slip` | `-0.2` | **`-1.0`** (`\|v_xyz\| + 0.20 \|ω_z\|`) | Penalizes both linear skating (`-0.70 to -1.00/s`) and planted-foot yaw pivoting during in-place turns; paired with `FeetContactReward` `max_stance_s = 1.2 s` so both feet must step. |
| `foot_impact_acc` | `-0.5` (`a_0` unspec.) | **`-0.5`**, **`a_0 = 75.0 m/s²`** | Contact-gated; already divides by `step_dt` internally (`|Δv_z| - 1.5 m/s` at 50 Hz) so it is not `dt`-compensated. |
| `foot_impact_vel` | `-1.5` (`v_0` unspec.) | **`-0.15`** (`dt`-comp.), **`v_0 = 0.6 m/s`** | Contact-gated pre-impact `max(|v_{z,t-1}|, |v_{z,t}|)` as a `dt`-invariant touchdown impulse; suppresses heavy flat stomping (`> 0.6 m/s`) while keeping controlled step-downs gentle. |
| `hip_pos` / `ankle_pos` | `-7.0` / `-10.0` | **`-1.5`** / **`-2.0`** + `hip_yaw_straight = -10.0` (`±0.12 rad` deadband when `\|wz_cmd\| < 0.2`) | Unlocks `hip_roll` and turning `hip_yaw` while preventing duck-footed (`> ±7°`) splay during straight walking/standing. |
| `joint_vel` | `-1e-3` | **`-3e-4`** (`flat_scale = 1.0`) | Cuts the `#1` swing-suppressing penalty (`-0.20/s -> ~-0.06/s`) globally; restoring `3×` (`-9e-4`) on flat ground caused a 2k-iter early freeze and suppressed foot lifting during `vx = 0` in-place turns, so flat high-stepping is capped via `FeetSwingClearanceReward` instead. |
| `PPO entropy_coef` | *(Unspecified)* | **`0.002`** | Prevents `Policy/mean_std` from stalling at `0.41–0.50` on obstacle returns (as occurred at `0.01` and `0.005`), cutting yaw/action jitter. |
| Terrain command & spawn | *(Unspecified)* | `lin_vel_x = (0.4, 1.0)`, tile-axis heading `±15°`, `10%` in-place turning (`vx=0, \|wz\| ∈ [0.3, 1.0]`), `flat` column `50%` free curved (`wz ∈ [-1.0, 1.0]`, `is_heading_env=False`), `0.6 m` back-offset | Eliminates low-speed stalling, oblique `1.41×` corner gaps, and mid-turn arrivals while training in-place yaw turning and full flat curved walking (`heading_deviation` and `cos_gate` gated on `is_heading_env`). |

---

## 3. Custom G1 Reward Formulations (`src/cref_mjlab/mdp/rewards.py`)

$$r_{\text{clearance}} = \mathbb{I}\!\left(\|u^{\text{cmd}}\|_2 \ge u_s\right) \cdot \mathbb{I}\!\left(\sum_{f \in \{L,R\}} c_{\text{filt}}^f = 1\right) \cdot \mathbb{I}\!\left(\max(v_{\text{fwd}}^{\text{swing}}, v_z^{\text{swing}}) \ge 0.2\text{ m/s}\right) \cdot \sum_{f \in \{L,R\}} \mathbb{I}_{\text{swing}}^f \frac{\operatorname{clamp}\!\left(z^{\text{sole},f} - z_{\text{ref}}^f,\; 0,\; h_{\text{eff}}^f\right)}{h_{\text{eff}}^f} \cdot d_{\text{flat}}^f$$

$$r_{\text{air}} = \frac{1}{\Delta t} \sum_{f \in \{L,R\}} \mathbb{I}_{\text{first}}^f \cdot \mathbb{I}_{\text{moving}} \cdot s_{\text{terr}} \Big([T_{\min} - T_{\text{air}}^f]_+ + w_{\text{over}}\,[T_{\text{air}}^f - T_{\max}]_+\Big), \qquad w_{\text{air}} = -0.75$$

- `r_clearance` sets $z_{\text{ref}}^f = \max(\max_{k \in \mathcal{W}} z_k^{\text{terr}}, z^{\text{stance}})$ in `foot_pointcloud` rays `x ∈ [-0.08, +0.35] m` (misses treated as $-\infty$ before flooring at $z^{\text{stance}}$), uses `h_eff = 0.08 m` (`d_flat = 1`) over rising obstacles (`> stance + 0.02 m`) and `0.04 m` otherwise, and applies linear decay `d_flat = clamp((0.14 - (z_sole - z_ref)) / 0.04, 0, 1)` only on verified flat terrain (`is_flat & ~obstacle_ahead`).
- `r_air` uses `(T_min, T_max, w_over, s_terr) = (0.40, 0.90, 0.5, 1.0)` on obstacles and `(0.28, 0.42, 1.0, 1.4)` on verified flat terrain (`_is_flat_terrain`).

---

## 4. Empirical Findings Summary

- **Verbatim X2 Table I on G1 (`CReF-G1-Flat`, iter 5k)**: Collapsed to `4.3–7.1 steps/s` micro-shuffling (`0.9–4.6 cm` lift, `0.048–0.137 s` air time). Under `dt = 0.02 s`, `feet_air_time = -2.5` gave only `+0.15/s` gradient, overpowered by `joint_vel = -1e-3` (`-0.20/s`), `hip_pos = -7.0`, and `ankle_pos = -10.0`.
- **Aggressive `20×–50×` sparse scaling (`feet_air_time = -50`, `foothold = +20`)**: Negative result — early penalties overwhelmed positive rewards (`Mean reward = -7.95`, `3×` value loss, episode length stalled at `67.6` steps).
- **Initial G1 calibration (`2026-12-03_17-36-41_full`, iter 5k)**: Unlocked leg lifting (`12.5–14.9 cm`, `2.8–2.95 Hz`, `1.7–2.1 cm` median foothold error) and obstacle climbing, but exposed uncapped `T_air` flamingo hovering and `entropy_coef = 0.005` stalling `mean_std = 0.408`.
- **Obstacle-conflict alignment (`2026-12-04_22-31-58_full`, iter 20k) & `2026-12-07_17-09-58_full` (iter 20k)**: Tile-axis commands/spawn + `ang_vel_tracking = 2.5` eliminated pad circling (`error_vel_yaw = 0.60`, `out_of_terrain_bounds = 0.17`), but exposed four remaining issues: (1) uncompensated `dt = 0.02` shrank `foothold_placement` to `+0.057/s` (`0.8%` of total reward), leaving same-step stair climbing unpenalized; (2) `TARGET_BASE_HEIGHT = 0.75 m` (vs. `0.757 m` straight-leg lockout) with sharp L1 `exp(-10|e|)` prevented stance-knee bending on `stairs_down`, causing edge-sliding; (3) `cref_terrain_levels_vel` promoted fallen episodes past `3.0 m` (`stairs_down` spiked to `6.67` by iter 499 before walking stabilized), while `update_env_origins` wrap-around caps a 100%-promoting policy's stationary mean at `6.00`; (4) `threshold_s = 0.5 s` exceeded G1's natural `0.30–0.45 s` stair cadence. All four were resolved via `dt`-compensated impulse rewards (`foothold_placement = 0.25` initially with `T_air >= 0.25 s`, `feet_air_time = -0.75` on `[0.4, 0.9] s`, `foot_impact_vel = -0.05`; subsequently tuned to `T_air >= 0.20 s` and `foot_impact_vel = -0.15`), Gaussian `base_height` at `0.70 m` (`sigma = 0.02`), and fall-free `4.2 m` curriculum promotion with `max_level_frac` logging.

---

## 5. Validation Protocol & Pass Criteria

1. **Local checks**: `uv run ruff check src tests scripts` and targeted `uv run pytest -v tests/<affected>.py` (plus bounded smoke test when modifying training config).
2. **Flat-terrain diagnostic (`CReF-G1-Flat`, 3k–5k iters)**:
   - `Train/mean_episode_length` $\approx 950\text{–}1000$ by iter `~500`, `Loss/value < 0.05`, smooth `Policy/mean_std` convergence.
   - Controlled rollouts: step frequency **`2.0–2.8 steps/s`**, air time **`0.25–0.45 s`**, peak foot lift **`≥ 8–12 cm`**, single-support duty **`≥ 50–75%`**, forward foothold error **`< 5 cm`**.
3. **Full-terrain (`CReF-G1-Full`)**: Steady curriculum progression across all 4 obstacle columns (`stairs_up`, `stairs_down`, `gap`, `platform`) and Table II / Fig. 4 evaluation benchmarks.
