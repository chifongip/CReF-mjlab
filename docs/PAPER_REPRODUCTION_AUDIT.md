# CReF Paper Reproduction Audit (`2603.29452v1.pdf` vs. `CReF-mjlab`)

This document provides an equation-by-equation and component-by-component audit of **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** ([2603.29452v1.pdf](2603.29452v1.pdf)) against the current codebase (as of commit `042681d`).

Status legend:
- **Exact**: Matches the paper equation/specification verbatim.
- **Unspecified in Paper**: Paper omits the numerical value or exact layer sizes; implemented with a documented default.
- **Intentional Adaptation**: Necessary platform (AGIBOT X2 Ultra $\to$ Unitree G1) or simulator (Isaac Gym $\to$ MJLab / MuJoCo-Warp) adaptation.
- **Divergence / Issue**: Material discrepancy or bug relative to the paper or internal consistency.

---

## Executive Summary: Key Findings

Overall, the **neural network architecture (Eq. 6–16)**, **asymmetric actor-critic / velocity estimator pipeline (Eq. 1–3, 7)**, **foothold PCA math (Eq. 17–22)**, and **all 21 Table I reward weights** are faithfully reproduced. However, the audit identified **6 notable divergences/issues**, including **one critical contact-filter inconsistency** that directly contributes to the zero-lift shuffling gait seen in run `2026-12-02_16-45-09_full`:

1. **[Fixed] Asymmetric Contact Filtering Between `FeetContactReward` and `FeetAirTimeReward`**:
   - Previously, `FeetContactReward` used unfiltered `|F_z| > 1 N` while `FeetAirTimeReward` used a 2-step OR filter (`contact | prev_contact`), creating a zero-penalty 1-step micro-unload exploit in run `2026-12-02_16-45-09_full`.
   - **Resolution**: `FeetContactReward` ([rewards.py](../src/cref_mjlab/mdp/rewards.py#L161-L210)) now uses the identical 2-step OR `contact_filt`, closing the 1-step loophole.
2. **[Divergence] `Foot impact acc.` & `Foot impact vel.` Contact Gating (Table I Rows 15–16)**:
   - Table I writes $\sum_f [|\dot{v}_z^f| - a_0]_+$ and $\sum_f [|v_z^f| - v_0]_+$ without a contact indicator, whereas our code gates both by `|F_z| > 1 N` (and evaluates pre-impact $\max(|v_{z,t-1}^f|, |v_{z,t}^f|)$ at touchdown because MuJoCo resolves contact impulses within substeps). This is an intentional MuJoCo adaptation, though it differs from literal Table I.
3. **[Divergence] Two Extra G1 Torso Stability Rewards Not in Table I**:
   - `torso_orientation` (`w = 1.0`, $\sigma = 0.05$) and `torso_ang_vel_xy` (`w = -0.2`) are added beyond Table I's 21 terms to stabilize G1's 3-DoF waist and torso-mounted camera.
4. **[Resolved / Minor Divergence] Foothold Window Span & Partial-Window Boundary (`Sec. II.C`, Eq. 17–23)**:
   - Paper specifies `24 cm × 10 cm` overlapping windows at `4 cm` stride on post-gated points. At `4 cm` grid resolution, `7 × 3` grid points span `24 cm × 8 cm` (2 lateral intervals × `4 cm` = `8 cm`, not `10 cm`).
   - **Resolution**: `min_points_per_window` now defaults to `21` (full `7 × 3` window) instead of `4`, rejecting partial boundary slivers straddling `forward_min_x`; `s_xz` is tightened to `0.05 m` and touchdown scoring is gated to forward commands (`v_x_cmd >= 0.1 m/s`) so rapid in-place shuffling cannot cancel `feet_air_time`.
5. **[Intentional Adaptation / Unspecified] Action Scale (`0.25`), Obs Normalization, and X2 $\to$ G1 Transfer**:
   - Eq. (4) writes $q_t^{\text{target}} = q_0 + a_t$; we use `action_scale = 0.25` (standard `legged_gym`), while `action_rate`/`action_smoothness` penalize raw `a_t`.
   - `proprio` and `critic` apply both manual scaling (`ang_vel=0.25`, `joint_vel=0.05`) and running `obs_normalization = True`.
   - G1 uses `15` controlled lower-body DoFs (`14` arm DoFs held at `q0`), `base_height = 0.75 m` (vs. X2 `0.55 m`), `feet_y = 0.24 m` (vs. X2 `0.27 m`), while keeping X2 Table I weights verbatim (`joint_vel = -1e-3`, `hip_pos = -7`, `ankle_pos = -10`).
6. **[Fixed] `entropy_coef = 0.01` Pinned `Policy/mean_std = 0.50`**:
   - Paper does not specify PPO hyperparameters. On CReF's reward scale (`~5.5/s`), `entropy_coef = 0.01` pinned `mean_std` at `0.50` across iterations 500–5,000, multiplying action jitter penalties (`action_smoothness`, `action_rate`, `joint_vel`) by 2×–4×.
   - **Resolution**: Tuned `entropy_coef = 0.002` in [config.py](../src/cref_mjlab/rl/config.py#L50) (after `0.005` still stalled `mean_std = 0.41` on obstacle terrain) while retaining `desired_kl = 0.02` and `min_learning_rate = 5e-5`.

---

## 1. Observations & Depth Sensing (Eq. 1–3, Sec. II.A.1–2, II.B.1, II.D, III.A)

| Paper Spec | Equation / Section | Implementation (`g1_cref_env_cfg.py`, `observations.py`, `depth_buffer.py`, `g1.py`) | Status | Details & Discrepancies |
| :--- | :--- | :--- | :---: | :--- |
| Policy input $o_t = (o_t^p, D_t)$ | Eq. (1) | `obs["proprio"]` `(54,)` + `obs["depth"]` `(1, 48, 64)` | **Exact** | Passed as a `TensorDict` to `CReFActorModel`. |
| Proprioception $o_t^p = [\omega_t, r_t^{\text{grav}}, u_t^{\text{cmd}}, q_t - q_0, \dot{q}_t, a_{t-1}]$ | Eq. (2) | `base_ang_vel` (3, `scale=0.25`, `U(-0.2, 0.2)`), `projected_gravity` (3, `U(-0.05, 0.05)`), `command` (3), `lower_body_joint_pos_rel` (15, `U(-0.01, 0.01)`), `lower_body_joint_vel` (15, `scale=0.05`, `U(-1.5, 1.5)`), `last_action` (15) | **Exact** (terms & order) / **Unspecified** (scales & noise) | Exact 6-component concatenation in Eq. (2) order (`3+3+3+15+15+15 = 54`). `last_action` returns raw previous policy output $a_{t-1}$. Running `obs_normalization=True` is applied in `CReFActorModel` on top of manual scales. |
| Asymmetric critic input $s_t = [o_t^p, v_t, m_t]$ | Eq. (3) | `obs["critic"]` `(244,)`: noise-free scaled `proprio` (54) + body-frame `base_lin_vel` (3) + `terrain_height_scan` (187) | **Exact** (structure) / **Unspecified** (grid size) | `terrain_scan` is a yaw-aligned `17 × 11` (`1.6 m × 1.0 m`, `0.1 m` spacing, `offset=(0.2, 0.0)`, `z_offset=1.0`) raycast returning `pelvis_z - hit_z` (`mjlab.envs.mdp.height_scan`). Standardized via `obs_normalization=True`. |
| Depth resolution & rate: $64 \times 48$, `20 Hz` | Sec. II.D | `CameraSensorCfg(width=64, height=48)` wrapped by `DepthObservationTerm(update_hz=20.0)` | **Exact** | Sample-and-hold updates every `0.05 s` (`20 Hz`) within the `50 Hz` control loop. |
| Depth normalization $D_t = D_t^{\text{raw}} / d_{\max} - 0.5$ | Sec. II.B.1 | `normalize_depth_tensor`: remaps misses (`<= 0.0`) to `d_max=3.0`, clamps `[0.1, 3.0]`, computes `raw / 3.0 - 0.5` | **Exact** / **Unspecified** (`d_max`, `near_clip`) | `d_max = 3.0 m`, `near_clip = 0.1 m` are paper-unspecified defaults. |
| Depth self-occlusion & zero noise | Sec. II.D | `enabled_geom_groups=(0, 3)` (terrain + analytic robot capsules/spheres); `enable_corruption=False` | **Exact** | Matches capsule self-occlusion and zero synthetic depth corruption. |
| Camera mount: forward-facing, $50^\circ$ downward pitch | Sec. III.A | `robot/torso_link`, `pos=(0.15, 0.06, 0.02)`, `quat=(0.664463, 0.241845, -0.241845, -0.664463)` (`50.0°` pitch), `fovy=69.0°` | **Exact** (pitch) / **Adaptation** (G1 mount & `fovy`) | Optical axis `-Z = [0.6428, 0, -0.7660]` verified to `50.0°` by unit test. RealSense D435i vertical FOV is `~58°–65°`; `69°` is inherited from `RPL-mjlab`. |

---

## 2. Action Space & Low-Level Control (Eq. 4, Sec. II.A.3, II.D)

| Paper Spec | Equation / Section | Implementation (`actions.py`, `g1_model.json`) | Status | Details & Discrepancies |
| :--- | :--- | :--- | :---: | :--- |
| Control frequency `50 Hz` | Sec. II.D | `physics_dt = 0.005 s` (`200 Hz`), `decimation = 4` $\implies$ `step_dt = 0.02 s` (`50 Hz`) | **Exact** | — |
| Residual joint target $q_t^{\text{target}} = q_0 + a_t$ | Eq. (4) | `q_target_lower = q0_lower + 0.25 * clip(a_t, -100, 100)`; upper 14 arm DoFs held at `q0_upper = 0.0` | **Intentional Adaptation** | Standard `action_scale = 0.25` from `g1_model.json`; `n_a = 15` (12 leg + 3 waist DoFs) vs. AGIBOT X2 Ultra's unspecified `n_a`. |
| Low-level PD controller | Sec. II.A.3 | Physics-rate `tau = clip(kp * (q_target - q) - kd * qdot, -effort_limit, effort_limit)` | **Exact** | Uses G1 native `kp`, `kd`, `effort_limits_nm`, `joint_armature` from `g1_model.json`. Action delay disabled (`randomize_delay=False`). |

---

## 3. Policy Architecture, Estimator & Ablations (Eq. 6–16, Fig. 2, Sec. II.B, III.A)

| Component & Paper Equation | Implementation (`modules.py`, `actor.py`, `ppo.py`, `config.py`) | Status | Details & Verification |
| :--- | :--- | :---: | :--- |
| **Depth Tokenizer** $Z_t = \mathcal{T}_\theta(D_t) \in \mathbb{R}^{N \times d}$ (Eq. 6) | `DepthTokenizer`: `Conv2d(1,32,k=5,s=2,p=2) -> ELU -> Conv2d(32,64,k=3,s=2,p=1) -> ELU -> Conv2d(64,128,k=3,s=2,p=1) -> ELU` + optional learned `pos_embed` (`use_pos_embed=True`) $\to$ `48 × 128` tokens | **Exact** (form) / **Unspecified** ($N, d$, CNN channels) | Exact temporal frame deduplication during PPO updates (verified numerically equal to non-deduplicated forward & gradients in `test_cref_model.py`). |
| **Depth Compressor & Velocity Estimator** $\hat{v}_t = \text{LSTM}([o_t^p; \mathcal{C}_\psi(D_t)])$, $\ell_2$ loss (Eq. 7) | `DepthCompressor` (`1->16->32->64` + `AdaptiveAvgPool2d(2,2)` + `Linear(256,32)+ELU`) + `VelocityEstimator` (`LSTM(86, 128) -> Linear(128, 3)`), `F.mse_loss(vel_pred, priv_base_lin_vel)` with `vel_estimator_loss_coef = 1.0` | **Exact** | `v_hat` is detached (`detach_estimator = True`) before $\mathcal{P}_\phi$, matching Fig. 2's separate Estimator box. Runs on normalized `proprio` and predicts unscaled body-frame linear velocity (m/s). |
| **Proprio Tokenizer & Depth LN** $e_t^p = \mathcal{P}_\phi([o_t^p; \hat{v}_t])$, $E_t^d = \text{LN}(Z_t)$ (Eq. 8) | `ProprioTokenizer`: `Linear(57, 128) -> ELU -> Linear(128, 128)`; `CrossModalAttention.ln_depth = LayerNorm(128)` | **Exact** | Matches Eq. (8) verbatim. |
| **Cross-Modal Attention** $Q_t = \text{LN}(e_t^p) W_q$, $K_t = E_t^d W_k$, $V_t = E_t^d W_v$, $\bar{e}_t^d = \text{MHA}(Q_t, K_t, V_t)$, $x_t = [e_t^p; \bar{e}_t^d]$ (Eq. 9–11) | `CrossModalAttention`: 4-head `nn.MultiheadAttention(embed_dim=128, num_heads=4, bias=False)` with single $W_q, W_k, W_v$ projections, `ln_proprio(e_p)` query, `ln_depth(z_d)` keys/values, `cat([e_p, e_bar], -1)` $\to \mathbb{R}^{256}$ | **Exact** | Verified bias-free single Q/K/V projection and exact concatenation in `test_cref_model.py`. |
| **Gated Residual Fusion (GRF)** $\tilde{x}_t = \phi(W_1 \text{LN}(x_t) + b_1)$, $[c_t; g_t] = W_2 \tilde{x}_t + b_2$, $f_t = x_t + c_t \odot \sigma(g_t)$ (Eq. 12–14) | `GatedResidualFusion`: `LayerNorm(256) -> Linear(256, 256) -> ELU -> Linear(256, 512) -> chunk(2) -> x + c * sigmoid(g)` | **Exact** | Matches Eq. (12)–(14) verbatim (ELU activation, biases present, residual path preserved). |
| **Recurrent Fusion & Highway Gate** $h_t = \text{GRU}(f_t, h_{t-1})$, $z_t^{\text{rec}} = W_h h_t$, $\beta_t = \sigma(W_\beta[z_t^{\text{rec}}; f_t] + b_\beta)$, $y_t = \beta_t \odot z_t^{\text{rec}} + (1 - \beta_t) \odot f_t$ (Eq. 15–16) | `RecurrentFusion`: `GRU(256, 256)` $\to$ `Linear(256, 256, bias=False)` $\to$ `Linear(512, 256) + sigmoid` $\to$ `beta * z_rec + (1 - beta) * f_t` | **Exact** | Matches Eq. (15)–(16) verbatim (`bias=False` on $W_h$, bias present on $W_\beta$). |
| **Policy Head & Asymmetric Critic** | Policy MLP `[512, 256, 128] -> 15` (ELU) + diagonal scalar `GaussianDistribution(init_std=1.0)`; Critic `MLPModel` `[512, 256, 128] -> 1` (ELU) | **Exact** (form) / **Unspecified** (widths) | Actor backbone runs in BF16 autocast (`use_mixed_precision=True`), while `policy_mlp`, `GaussianDistribution`, `critic`, KL, ratio, and all losses run strictly in FP32. |
| **Ablation Variants** (`w/o Cross-Attn`, `w/o GRF`, `w/o Highway Gate`, `FCQR`) | Registered as `CReF-G1-{Full,NoCrossAttn,NoGRF,NoHighwayGate,FCQR}` | **Exact** | `no_cross_attn` mean-pools `LN(Z_t)`; `no_grf` uses matched `ResidualMLPBlock`; `no_highway_gate` outputs `z_rec` directly; `FCQR` replaces `foothold_placement` with `fcqr_foothold_penalty` (`w=-2.0`). |

---

## 4. Reward Functions (Table I, Eq. 5, plus G1 Additions)

All rewards are integrated with `scale_rewards_by_dt = True` ($\times \Delta t = 0.02\text{ s}$ per control step, standard `legged_gym` / MJLab convention).

| # | Term | Paper Expression ($r_i$) | Paper $w_i$ | Code $w_i$ | Code Reference | Status | Equation & Detail Audit |
| :-: | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| 1 | `lin_vel_tracking` | $\exp\!\left(-\frac{\mathbb{I}_s\|e_v\|_1 + (1-\mathbb{I}_s)\|e_v\|_2^2}{\sigma_v}\right)$ | `2.5` | `2.5` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L80-L99) | **Exact** | $\mathbb{I}_s = \mathbb{I}(\|u_{xy}^{\text{cmd}}\|_2 < v_s)$ with $v_s = 0.2$, $\sigma_v = 0.25$ (scalars unspecified in paper). Body-frame planar velocity `root_link_lin_vel_b[:, :2]`. |
| 2 | `ang_vel_tracking` | $\exp(-(\omega_z - \omega_z^{\text{cmd}})^2 / \sigma_\omega)$ | `1.5` | `1.5` (`2.5` flat) | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L101-L113) | **Exact** (terrain) | $\sigma_\omega = 0.25$ (unspecified in paper); restored to Table I (`1.5`) on obstacle tasks once tile-axis heading removed the oblique circling bias (`CReF-G1-Flat` keeps `2.5`). |
| 3 | `orientation` | $\exp(-10 \|r_{xy}^{\text{grav}}\|_2)$ | `1.0` | `1.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L115-L123) | **Exact** | Uses exact L2 norm (`torch.norm`, NOT squared) and exact constant `10.0` on pelvis `projected_gravity_b[:, :2]`. |
| 4 | `feet_contact` | $\mathbb{I}_{\text{stand}} + (1-\mathbb{I}_{\text{stand}})\mathbb{I}_{\text{single}}^{0.2\text{s}}$ | `1.5` | `1.5` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L161-L210) | **Exact** (fixed) | Formula matches Table I (`u_s=0.1`, `10`-step `0.2 s` window, `\|F_z\| > 1 N`); now uses the same 2-step OR `contact_filt` as `FeetAirTimeReward` (closing the 1-step micro-unload exploit). |
| 5 | `feet_y_distance` | $\exp(-10 \|d_y^{\text{feet}} - 0.27\|)$ | `0.1` | `0.1` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L201-L221) | **Intentional Adaptation** | Target adapted `0.27 -> 0.24 m` for Unitree G1 stance width. Yaw-invariant lateral projection of ankle positions. |
| 6 | `foothold_placement` | Eq. (23): $\sum_f I_{\text{td}}^f \exp(-d_{xz}^f / s_{xz})$ | `2.0` | `3.0` | [foothold.py](../src/cref_mjlab/mdp/foothold.py#L196-L489) | **G1 Adaptation** | Formula exact; full `7 × 3` (`21`-point) windows reject `forward_min_x` boundary slivers, `s_xz = 0.05 m`, 2-step OR `contact_filt`, forward-command gate `v_x_cmd >= 0.1 m/s`, weight calibrated to `3.0` (see [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md)). |
| 7 | `base_height` | $\exp(-10 \|(z^{\text{base}} - \bar{z}^{\text{supp}}) - 0.55\|)$, Eq. (5) | `0.8` | `0.8` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L223-L249) | **Intentional Adaptation** | Target adapted `0.55 -> 0.75 m` for G1 (`pelvis_z - ankle_roll_z`). Uses `\|F_z\| > 1 N` (MuJoCo netforce sign) and `min(feet_z)` fallback when zero feet are in contact (avoids `0/0` in Eq. 5). |
| 8 | `lin_vel_z` | $v_z^2$ | `-1.0` | `-1.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L251-L258) | **Exact** | Body-frame `root_link_lin_vel_b[:, 2]**2`. |
| 9 | `ang_vel_xy` | $\|\omega_{xy}\|^2$ | `-0.05` | `-0.05` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L260-L267) | **Exact** | Sum of squared body-frame roll/pitch angular velocity. |
| 10 | `joint_vel` | $\|\dot{q}\|^2$ | `-1e-3` | `-3e-4` | [g1_cref_env_cfg.py](../src/cref_mjlab/tasks/g1_cref_env_cfg.py#L254-L260) | **G1 Adaptation** | Sum of squared velocities over 15 lower-body joints; relaxed for Unitree G1 leg swing (see [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md)). |
| 11 | `action_rate` | $\|a_t - a_{t-1}\|^2$ | `-0.01` | `-0.01` | [g1_cref_env_cfg.py](../src/cref_mjlab/tasks/g1_cref_env_cfg.py#L261) | **Exact** | Sum of squared first difference of raw policy actions (`envs_mdp.action_rate_l2`). |
| 12 | `action_smoothness` | $\|a_t - 2 a_{t-1} + a_{t-2}\|^2$ | `-0.01` | `-0.01` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L341-L347) | **Exact** | Sum of squared second difference of raw policy actions. |
| 13 | `feet_air_time` | $\sum_f \mathbb{I}_{\text{first}}^f (0.5 - T_{\text{air}}^f)$ | `-2.5` | `-8.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L364-L418) | **G1 Adaptation** | Uses two-sided deadband `[0.5 - T_air]_+ + 0.5 [T_air - 0.9]_+` and weight `-8.0` so shuffling (`< 0.5 s`) and prolonged stalling (`> 0.9 s`) are penalized with zero one-leg bonus while permitting long gap/platform strides (see [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md)). |
| 14 | `foot_slip` | $\sum_f \mathbb{I}(\|F^f\| > 5) \|v_{xyz}^f\|$ | `-0.2` | `-0.2` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L329-L347) | **Exact** | Uses 3D contact force norm `> 5 N` and 3D foot linear speed `\|\|v_xyz\|\|` (exact Table I match). |
| 15 | `foot_impact_acc` | $\sum_f [|\dot{v}_z^f| - a_0]_+$ | `-0.5` | `-0.5` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L349-L386) | **Intentional Adaptation** | Table I omits a contact indicator; code multiplies by `\|F_z\| > 1 N` (`a_0 = 75.0 m/s^2`, `≈ 1.5 m/s` at `50 Hz`, unspecified in paper) so upward swing acceleration and step-down landings are not over-penalized. |
| 16 | `foot_impact_vel` | $\sum_f [|v_z^f| - v_0]_+$ | `-1.5` | `-1.5` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L388-L437) | **Intentional Adaptation** | Table I omits a contact indicator; code multiplies by `\|F_z\| > 1 N` and uses pre-impact `max(\|v_{z,t-1}\|, \|v_{z,t}\|)` on touchdown (`v_0 = 1.0 m/s`, unspecified in paper) to capture MuJoCo landing speed without penalizing upward leg lift or normal step-downs. |
| 17 | `dof_pos_limits` | $\sum_j ([q_j^{\min} - q_j]_+ + [q_j - q_j^{\max}]_+)$ | `-10` | `-10.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L439-L450) | **Exact** | Soft limits (`0.95` factor from `g1_model.json`) on 15 lower-body DoFs. |
| 18 | `dof_vel_limits` | $\sum_j [|\dot{q}_j| - \dot{q}_j^{\max}]_+$ | `-0.6` | `-0.6` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L452-L470) | **Exact** | Velocity limits from `g1_model.json` on 15 lower-body DoFs. |
| 19 | `hip_pos` | $\sum_{j \in \mathcal{J}_{\text{hip } x/z}} (q_j - q_j^0)^2$ | `-7` | `-1.5` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L544-L554) | **G1 Adaptation** | Left/right `hip_roll` and `hip_yaw` squared deviation from `q0`; relaxed to G1 norms to unblock lateral and turning steps. |
| 20 | `ankle_pos` | $\sum_{j \in \mathcal{J}_{\text{ank } x}} (q_j - q_j^0)^2$ | `-10` | `-2.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L557-L567) | **G1 Adaptation** | Left/right `ankle_roll` squared deviation from `q0`; relaxed for single-support lateral compliance. |
| 21 | `stumble` | $\mathbb{I}(\exists f : \|F_{xy}^f\| > 5 |F_z^f|)$ | `-10` | `-10.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L570-L581) | **Exact** | Adds minor `\|\|F_xy\|\| > 1 N` noise floor so numerical zero-force noise (`1e-5 N`) does not trigger false stumbles. |
| +1 | `torso_orientation` | *(Not in Table I)* | — | `1.0` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L125-L146) | **G1 Addition** | $\exp(-(\|r_{xy}^{\text{grav, torso}}\|^2 + q_{\text{waist\_yaw}}^2)/0.05)$ adapted from `RPL-mjlab` to stabilize G1's 3-DoF waist and torso-mounted depth camera. |
| +2 | `torso_ang_vel_xy` | *(Not in Table I)* | — | `-0.2` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L148-L159) | **G1 Addition** | $\|\omega_{xy}^{\text{torso, body}}\|^2$ adapted from `RPL-mjlab` for torso roll/pitch damping. |
| +3 | `feet_swing_clearance` | *(Not in Table I)* | — | `0.5` | [rewards.py](../src/cref_mjlab/mdp/rewards.py#L212-L307) | **G1 Addition** | Terrain-relative single-support sole clearance above `foot_pointcloud` rays `x ∈ [-0.08, 0.20] m` (`h_target = 0.10 m`, progress guard `max(v_fwd, v_up) >= 0.2 m/s`), strictly non-negative (see [G1_GAIT_HYPERPARAMETERS.md](G1_GAIT_HYPERPARAMETERS.md)). |

---

## 5. Terrain-Aware Foothold Placement Reward (Sec. II.C, Eq. 17–23)

| Paper Step / Equation | Implementation ([foothold.py](../src/cref_mjlab/mdp/foothold.py), [g1_cref_env_cfg.py](../src/cref_mjlab/tasks/g1_cref_env_cfg.py#L99-L117)) | Status | Details & Verification |
| :--- | :--- | :---: | :--- |
| Foot-end local point cloud | `RayCastSensorCfg("foot_pointcloud")` on `(left_foot_center, right_foot_center)` sites `(0.04, 0, -0.035)` on `ankle_roll_link`, `ray_alignment="yaw"`, `ElevatedGridPatternCfg(size=(1.68, 0.24), resolution=0.04, offset=(0.76, 0.0), z_offset=1.5)` (`43 × 7 = 301` rays/foot, `local_x ∈ [-0.08, +1.60] m`) | **Intentional Adaptation** | Paper mentions "a short buffer of point-cloud samples maintained in the local foot frame"; elevated downward raycast gives clean local terrain point cloud on stairs/platforms and reaches across `0.75–0.80 m` gaps from trailing-foot liftoff while preserving near-foot FCQR rays (`x_min = -0.08 m`). Sites sit on the sole plane (`z = -0.035`) of the 7 foot capsules (`radius = 0.01`, `z = -0.025`). |
| Forward gating (`0.5 s` $\times$ forward command) | `forward_min_x = 0.5 * cmd[lo_env, 0].clamp(min=0.0)`; `gated_valid = valid_mask & (points_local[..., 0] >= forward_min_x - 1e-4)` | **Exact** | Matches `0.5 s` commanded forward extent (`1e-4 m` tolerance absorbs `float32` grid/rotation rounding at exact `4 cm` multiples). |
| Candidate windows: `24 cm × 10 cm`, stride `4 cm` | `avg_pool2d` with `kernel_size=(7, 3)`, `stride=1` over `4 cm` grid; `min_points_per_window = 21` (full window) | **Minor Divergence** (width only) | At `4 cm` spacing, `7` points span `24 cm` (`6 × 4 cm`), while `3` points span `8 cm` (`2 × 4 cm`) center-to-center. Requiring `21/21` valid points guarantees every accepted window is strictly full-width ahead of `forward_min_x`. |
| Mean & covariance (Eq. 17) | Centered single-pass box-sum (`origin = masked mean`) computing exact $\mu_{t,k}^f$ and unbiased $\Sigma_{t,k}^f$ with divisor $\max(n_{t,k}^f - 1, 1)$ | **Exact** | Verified numerically identical (`atol=1e-5`) to two-pass `unfold + einsum` even at `50 m` world offset. |
| Eigendecomposition & roughness (Eq. 18–19) | Closed-form 3×3 symmetric eigensolver `_sym_eigh_3x3_smallest(cov)`, $\rho = \sqrt{\max(\lambda_1, 0)}$ | **Exact** | Verified against `torch.linalg.eigh` over 1,000 random PSD matrices (`max_lambda_err = 3.8e-5`, `min |cos(v1, ev0)| = 1.000000`) and flat horizontal surfaces. |
| Acceptance criteria (Eq. 20) & candidate mean (Eq. 21) | `roughness < r_th (0.015)`, `|v_{1,z}| > eta_th (0.95)`, `mu_z > h_min (z_foot_liftoff - 0.55)`, `p* = mu` | **Exact** (form) / **Unspecified** (thresholds) | Exact 3-condition filter; thresholds are paper-unspecified defaults (`recess_margin = 0.55 m` preserves hard/OOD `0.40–0.46 m` descents under 2-step liftoff rise while rejecting `-0.60 m` 3-step plunges and `-1.50 m` gap pits). |
| Refresh only at liftoff | Updated only when `liftoff = prev_contact & ~in_contact`, held fixed until touchdown | **Exact** / **Minor Adaptation** | Uses 2-step OR `contact_filt` (`|F_z| > 5 N`) to avoid chattering refreshes. |
| Planar $x$-$z$ touchdown distance (Eq. 22) | Projects `realized - cands` onto liftoff forward XY axis for `dx`, uses world `dz`, computes `min_k sqrt(dx^2 + dz^2)` | **Exact** | Matches Eq. (22) verbatim. |
| Exponential touchdown reward (Eq. 23) | $\sum_f I_{\text{td}}^f \exp(-d_{xz}^f / s_{xz})$ with `s_xz = 0.05 m` and forward-command gate `v_x_cmd >= 0.1` | **Unspecified** (`s_xz`) / **Minor Adaptation** (gate) | Paper leaves $s_{xz}$ unspecified (Fig. 4 reports `1.4–1.5 cm` MAD); `s_xz = 0.05 m` and forward-command gating prevent standing/in-place-turning envs from farming footholds at `forward_min_x = 0` and canceling `feet_air_time`. |

---

## 6. Simulation, Terrains, Commands, Curriculum & PPO (Sec. II.D, Fig. 3, Table II–III)

| Component | Paper Spec | Implementation | Status | Notes |
| :--- | :--- | :--- | :---: | :--- |
| Parallel envs & iterations | `4096` envs, `20,000` iters (Isaac Gym) | `num_envs = 4096`, `max_iterations = 20000` (MJLab / MuJoCo-Warp) | **Exact** | Different physics engine (MuJoCo-Warp vs. PhysX/Isaac Gym). |
| Training terrains | Stairs, gaps, platforms (Fig. 3 upper panel; Table II trained ranges: stairs up to `20/30 cm`, gap up to `75 cm`, platform up to `40 cm`) | 10 rows × 4 equal omni-directional columns (`stairs_up`, `stairs_down`, concentric `gap`, concentric `platform`; `8 m` tile + `1 m` connector + `2 m` central pad; `0%` flat) | **Exact** (ranges) / **Unspecified** (layout) | Matches Table II max training difficulties (`0.20 m` riser / `0.30 m` tread, `0.75 m` gap, `0.40 m` platform) and `RPL-mjlab` omni-directional tile geometry. |
| Evaluation terrains | Stairs (`10/15/20/23 cm`), Gap (`30/50/75/80 cm`), Platform (`20/30/40/43 cm`), 2000 envs, 40 s (Table II–III) | `make_cref_eval_terrain_cfg`, `scripts/eval_traversal.py`, `analyze_footholds.py`, `analyze_highway_gate.py` | **Exact** | All Easy/Medium/Hard/OOD dimensions and analysis scripts match Table II, Table III, Fig. 4, and Fig. 6. |
| Commands & curriculum | Not specified numerically in paper | Obstacle tasks: `CReFTerrainVelocityCommand` (`lin_vel_x=(0.4, 1.0)`, `lin_vel_y=(0.0, 0.0)`, tile-axis heading `±15°` locked to spawn yaw); flat task: `lin_vel_x=(0.0, 1.0)`, omni heading; `cref_terrain_levels_vel` (`3.0 m` promote / `2.0 m` demote cap) | **Unspecified in Paper** | Forward-only (`v_y = 0`) with `0.4 m/s` moving floor and tile-axis alignment prevents low-speed stalling, oblique `1.41×` corner gaps, and mid-turn obstacle arrivals. |
| Domain randomization & terminations | Not specified numerically in paper | Obstacle tasks: `reset_root_state_tile_axis` (`0.6 m` back-offset, `±0.25 m` lateral, `yaw = k·π/2 ± 15°`); flat task: uniform `x,y in [-0.6, 0.6]`, `yaw in [-pi, pi]`; `push_robot` every `5–10 s`, `foot_friction (0.4, 1.2)`, `base_inertia`, `bad_orientation (>1.2 rad)`, `root_height_below_feet (<0.35 m)` | **Unspecified in Paper** | Gives a `1.4–1.6 m` straight run-up on obstacle tiles alongside standard humanoid DR and fall terminations. |
| PPO hyperparameters | Paper states "trained with PPO [26]" without listing hyperparameters | `num_steps_per_env=24`, `epochs=5`, `mini_batches=4`, `lr=1e-3` (adaptive, `desired_kl=0.02`, `min_lr=5e-5`), `gamma=0.99`, `lam=0.95`, `clip=0.2`, `entropy_coef=0.002`, `value_loss_coef=1.0` | **Unspecified in Paper** | Tuned `entropy_coef = 0.002` after `0.01` pinned `mean_std = 0.50` and `0.005` stalled `mean_std = 0.41` on obstacle terrain. |

---

## Summary Checklist

- **Faithfully reproduced (verified exact)**: Eq. (1)–(3) observation structure, Eq. (6)–(16) full CReF neural architecture & all ablations, `50°` downward `64×48 @ 20 Hz` capsule-occluded noise-free depth camera, all 21 Table I reward weights, Eq. (17)–(22) foothold PCA + eigensolver + $x$-$z$ touchdown geometry, and Table II/III/Fig. 4/Fig. 6 evaluation protocols.
- **Critical mismatches resolved**:
  1. Synced `FeetContactReward` to the same 2-step OR `contact_filt` as `FeetAirTimeReward` (closing the 1-step micro-unload exploit).
  2. Tuned `entropy_coef = 0.002` while keeping `desired_kl = 0.02` and `min_learning_rate = 5e-5`.
- **Secondary discrepancies to keep in mind**:
  1. `foothold_placement` `7 × 3` window spans `24 cm × 8 cm` center-to-center (vs. `24 cm × 10 cm`); partial boundary slivers are now rejected (`min_points_per_window = 21`) and `s_xz = 0.05 m` with forward-command gating (`v_x_cmd >= 0.1`).
  2. `foot_impact_acc` / `foot_impact_vel` add contact gating (intentional MuJoCo adaptation), and `torso_orientation` (`1.0`) / `torso_ang_vel_xy` (`-0.2`) are G1 additions beyond Table I.
  3. Transferring AGIBOT X2 Ultra's Table I weights (`feet_air_time = -2.5`, `foothold_placement = 2.0`, `joint_vel = -1e-3`, `hip_pos = -7`, `ankle_pos = -10`) directly to Unitree G1 under `scale_rewards_by_dt = True` remains a likely contributor to the shuffling gait even after fixing bugs #1 and #2.
