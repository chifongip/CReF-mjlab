# CReF Reproduction in MJLab (Unitree G1) — Implementation Plan

## 1. Goal & Scope

Reproduce **CReF: Cross-modal and Recurrent Fusion for Depth-conditioned Humanoid Locomotion** (`docs/2603.29452v1.pdf`, arXiv:2603.29452v1) inside `CReF-mjlab` using:
- Local editable `mjlab` (`../mjlab`, v1.6.0, `mujoco-warp~=4.0.1`, `rsl-rl-lib==5.5.2`) managed in a dedicated `uv` virtual environment.
- **Unitree G1 (29-DoF model, 15-DoF lower-body policy control)** assets copied locally into `CReF-mjlab/src/cref_mjlab/assets/robots/g1/` from `RPL-mjlab/src/rpl_mjlab/assets/robots/g1/` and `RPL-mjlab/src/rpl_mjlab/robots/g1/g1_model.json` (SHA-256 verified), using G1's native hardware and kinematic parameters directly. The policy controls the 15 lower-body DoFs (`lower_body_joint_names`: 12 leg + 3 waist joints), while the 14 upper-body arm joints (`upper_body_joint_names`) are held at their nominal standing pose via physics-rate PD control.
- Official `mjlab` sensors (`CameraSensor`, `RayCastSensor`, `ContactSensor`), using `cam_front_depth` mounted on `robot/torso_link` at `pos=(0.15, 0.06, 0.02)`, `fovy=69.00°`, pitched **`50°` downward** (`quat=(0.664463, 0.241845, -0.241845, -0.664463)`, matching CReF Sec. III.A).
- Local development and bounded empirical smoke tests on the local RTX 4090 Laptop GPU (16 GB VRAM), structured cleanly for full-scale training (`num_envs=4096`, `20,000` iterations) on a remote GPU server.

---

## 2. Paper Audit: Specified vs. G1-Native vs. Finalized Baseline Parameters

### 2.1 Explicitly Specified in `2603.29452v1.pdf`

| Category | Paper Specification | Source in Paper |
| :--- | :--- | :--- |
| Control / Sim Frequency | Control at **50 Hz**; 4096 envs, 20,000 iterations | Sec. II.D (p. 5) |
| Depth Stream | Resolution **$64 \times 48$** ($W \times H$), updated at **20 Hz**, normalized $D_t = D_t^{\text{raw}}/d_{\max} - 0.5$, **no synthetic depth corruption** | Sec. II.B.1 (p. 3), II.D (p. 5) |
| Camera Spec (Paper / X2) | Forward-facing Intel RealSense D435i, downward pitch **$50^\circ$**, effective real-world latency 20 ms | Sec. III.A (p. 5) |
| Observations | Actor: $o_t = (o_t^p, D_t)$, $o_t^p = [\omega_t, r_t^{\text{grav}}, u_t^{\text{cmd}}, q_t - q_0, \dot{q}_t, a_{t-1}]$; Critic: $s_t = [o_t^p, v_t, m_t]$ | Eq. (1)–(3) (p. 2) |
| Action Parameterization | Residual joint position target $q_t^{\text{target}} = q_0 + a_t$ tracked by low-level PD controller ($a_t \in \mathbb{R}^{n_a}$) | Eq. (4) (p. 2) |
| Architecture Equations | Depth tokenizer $\mathcal{T}_\theta(D_t) \to Z_t \in \mathbb{R}^{N \times d}$; Velocity estimator $\hat{v}_t = \text{LSTM}([o_t^p; \mathcal{C}_\psi(D_t)])$ with $\ell_2$ loss; Proprio tokenizer $\mathcal{P}_\phi([o_t^p; \hat{v}_t])$; Cross-Modal MHA ($Q=\text{LN}(e_t^p)W_q$, $K,V=\text{LN}(Z_t)W_{k,v}$); GRF ($\text{LN} \to \text{Linear+ELU} \to \text{Linear} \to x_t + c_t \odot \sigma(g_t)$); Recurrent Fusion (GRU $\to W_h h_t \to$ highway gate $\beta_t \odot z_t^{\text{rec}} + (1-\beta_t)\odot f_t$); MLP policy head | Sec. II.B, Fig. 2, Eq. (6)–(16) (pp. 3–4) |
| Reward Terms & Weights | All **21 reward terms and weights** in Table I (`2.5, 1.5, 1.0, 1.5, 0.1, 2.0, 0.8, -1.0, -0.05, -1e-3, -0.01, -0.01, -2.5, -0.2, -0.5, -1.5, -10, -0.6, -7, -10, -10`); exact constants: orientation `10`, single-foot window `0.2 s`, feet y `10`, base height `10`, support threshold `F_z > 1 N`, air time `0.5 s`, slip `||F|| > 5 N`, stumble `||F_xy|| > 5 |F_z|` | Table I, Eq. (5) (p. 3) |
| Foothold Placement | Command-conditioned forward gating at **`0.5 s`** $\times v_x^{\text{cmd}}$; overlapping windows **`24 cm × 10 cm`**, stride **`4 cm`**; covariance eigen-decomposition $\rho = \sqrt{\max(\lambda_1, 0)}$; criteria $\rho < r_{\text{th}}, |v_{1,z}| > \eta_{\text{th}}, \mu_z > h_{\min}$; refresh **only at liftoff**, evaluate $d_{xz}$ in $x$-$z$ plane **at touchdown**, $r_{\text{fh}} = \sum_f I_{\text{td}}^f \exp(-d_{xz}^f / s_{xz})$ | Sec. II.C, Eq. (17)–(23) (pp. 4–5) |
| Terrain Benchmark | Stairs: Easy `10/30 cm`, Med `15/30 cm`, Hard `20/30 cm`, OOD `23/30 cm`; Gap: `30/50/75/80 cm`; Platform: `20/30/40/43 cm` | Table II, Fig. 3 (pp. 5–6) |
| Analysis Protocols | Traversal SR (2000 envs, 40 s), Ascent vs. Descent stair failures (Table III), Stair foothold KDE/MAD/riser collision (2048 envs, Fig. 4), Highway gate analysis with risky posture `|roll| > 0.20 rad` or `|pitch| > 0.20 rad` (4096 envs, Fig. 6) | Sec. III.A–B (pp. 5–7) |

### 2.2 Adapted Directly to Unitree G1 Native Parameters (from `g1_model.json`, `g1_29dof_rev_1_0.urdf`, & `g1_29dof_freebase.xml`)

| Parameter | Paper (AGIBOT X2 Ultra) | Unitree G1 Native Value | Notes |
| :--- | :--- | :--- | :--- |
| Physics & Control dt | 50 Hz control | `physics_dt = 0.005 s`, `decimation = 4` (50 Hz) | Directly from `g1_model.json` |
| Standing Pose & Root Init | X2 nominal | `root_position = [0, 0, 0.8]`, `standing_joint_position_rad` | Directly from `g1_model.json` |
| Controlled Action Space | $a_t \in \mathbb{R}^{n_a}$ | **$n_a = 15$** (`lower_body_joint_names`: 12 leg + 3 waist joints) | 14 `upper_body_joint_names` held at nominal standing pose via PD |
| Proprioceptive Obs Dim | $o_t^p$ (Eq. 2) | **$\dim(o_t^p) = 54$** (`3 + 3 + 3 + 15 + 15 + 15`) | $\omega_t, r_t^{\text{grav}}, u_t^{\text{cmd}}, q_t - q_0, \dot{q}_t, a_{t-1}$ for controlled 15 DoFs |
| Actuator PD & Limits | X2 motors (120 N·m peak) | `kp`, `kd`, `effort_limits_nm`, `joint_armature`, `joint_velocity_limits`, `soft_limit_factor = 0.95`, `action_scale = 0.25` | Directly from `g1_model.json` (applied to all 29 joints; upper 14 hold $q_0$) |
| `Base height` target $h^*$ | `0.55 m` | **`0.75 m`** (`pelvis_z - ankle_roll_z`) | Fixed G1 target base height above supporting feet |
| `Feet y distance` target $d_y^*$ | `0.27 m` | **`0.24 m`** (`|y_left - y_right|`) | Fixed G1 target lateral foot spacing |
| Foot Geometric Center | X2 foot center | `(+0.04, 0.0, -0.035)` in `ankle_roll_link` frame | Sole-plane center of G1's 7 foot capsules (`radius = 0.01`, `z = -0.025`, matching `left_foot`/`right_foot` site in `g1.xml`) |
| Depth Camera Mount | D435i at $50^\circ$ pitch | **`cam_front_depth`** on `torso_link`: `pos=(0.15, 0.06, 0.02)`, **`50°` downward pitch** `quat=(0.664463, 0.241845, -0.241845, -0.664463)`, `fovy=69.00°` | Matches CReF Sec. III.A (`50°` downward optical axis `-Z = [0.6428, 0.0, -0.7660]`) |

### 2.3 Baseline Design Decisions — Finalized

1. **Action Space Dimension & Delay**:
   - Control the **15 lower-body DoFs** (`n_a = 15`: 12 leg + 3 waist joints from `g1_model.json["lower_body_joint_names"]`) with `action_scale = 0.25` ($q_t^{\text{target}} = q_0 + 0.25 a_t$).
   - Hold the **14 upper-body arm DoFs** (`upper_body_joint_names`) at their nominal standing pose $q_0^{\text{upper}}$ via physics-rate PD using `g1_model.json`'s `kp`, `kd`, and `effort_limits_nm`.
   - `delay_range` is disabled by default (`randomize_delay=False`), consistent with the paper.
2. **Neural Network Dimensions** (baseline matching Eq. 6–16 & Fig. 2):
   - **Depth Tokenizer $\mathcal{T}_\theta$**: 3-layer strided CNN on `(1, 48, 64)`: `Conv2d(1, 32, k=5, s=2, p=2) → ELU → Conv2d(32, 64, k=3, s=2, p=1) → ELU → Conv2d(64, 128, k=3, s=2, p=1) → ELU` + optional learned 2D positional embedding (`use_pos_embed=True`) $\implies$ feature map $6 \times 8 \implies$ **$N = 48$ tokens, $d = 128$**.
   - **Depth Compressor $\mathcal{C}_\psi$**: 3-layer strided CNN `1→16→32→64` (ELU) + `AdaptiveAvgPool2d((2, 2))` + `Linear(256, 32)` $\implies$ **32-d depth feature**.
   - **Auxiliary Velocity Estimator**: 1-layer `LSTM(54 + 32 = 86, 128)` $\to$ `Linear(128, 3)` $\to \hat{v}_t \in \mathbb{R}^3$. Detached (`v_hat.detach()`) before entering $\mathcal{P}_\phi$ (consistent with Fig. 2's separate Estimator box and Policy Gradient arrow), supervised with $\ell_2$ MSE loss weight $\lambda_{\text{vel}} = 1.0$.
   - **Proprioceptive Tokenizer $\mathcal{P}_\phi$**: MLP `54 + 3 = 57 → 128 → 128` (ELU) $\to e_t^p \in \mathbb{R}^{128}$.
   - **Cross-Modal Attention**: `MHA(embed_dim=128, num_heads=4, bias=False)` $\to \bar{e}_t^d \in \mathbb{R}^{128}$, concatenated to $x_t \in \mathbb{R}^{256}$.
   - **GRF**: `LayerNorm(256) → Linear(256, 256) → ELU → Linear(256, 512)` split into $c_t, g_t \in \mathbb{R}^{256}$; `w/o GRF` uses a matched-depth/width residual MLP (`LayerNorm(256) → Linear(256, 256) → ELU → Linear(256, 256)` + residual).
   - **Recurrent Fusion**: 1-layer `GRU(256, 256)` $\to W_h \in \mathbb{R}^{256 \times 256} \to z_t^{\text{rec}} \in \mathbb{R}^{256}$; Highway Gate `Linear(512, 256) + Sigmoid` $\to \beta_t \in (0, 1)^{256}$.
   - **Policy Head**: MLP `256 → 512 → 256 → 128 → 15` (ELU) + learnable diagonal `GaussianDistribution(init_std=1.0)`.
   - **Asymmetric Critic**: MLP `[512, 256, 128] → 1` (ELU) taking $s_t = [o_t^p, v_t, m_t]$ (`54 + 3 + 187 = 244`), where $m_t$ is a yaw-aligned `1.6 m × 1.0 m` (`0.1 m` spacing = `187` points) elevation grid via `RayCastSensor`.
   - **PPO Hyperparameters** (standard RSL-RL): `num_steps_per_env = 24`, `num_learning_epochs = 5`, `num_mini_batches = 4`, `learning_rate = 1e-3` (adaptive, `desired_kl = 0.02`, `min_learning_rate = 5e-5`), `gamma = 0.99`, `lam = 0.95`, `clip_param = 0.2`, `entropy_coef = 0.002`, `value_loss_coef = 1.0`, `max_grad_norm = 1.0`.
3. **Reward, Foothold & Depth Scalar Thresholds** (baseline defaults):
   - Depth sensor: `d_max = 3.0 m`, `near_clip = 0.1 m` (with `mujoco_warp` miss `0.0` remapped to `d_max`).
   - Velocity tracking & standing: $\sigma_v = 0.25$, $\sigma_\omega = 0.25$, $v_s = 0.2\text{ m/s}$, $u_s = 0.1\text{ m/s}$.
   - Foot impact: $a_0 = 25.0\text{ m/s}^2$, $v_0 = 0.5\text{ m/s}$ (applied during contact, with `FootImpactVelReward` evaluating pre-impact $\max(|v_{z,t-1}^f|, |v_{z,t}^f|)$ at touchdown).
   - G1 torso stability (adapted from `RPL-mjlab`): `torso_orientation` (`weight=1.0`, $\sigma=0.05$) and `torso_ang_vel_xy` (`weight=-0.2`) to stabilize the 3-DoF waist and torso-mounted `cam_front_depth` without locking waist roll/pitch balance assistance.
   - Observation normalization & scales: `obs_normalization=True` on actor `proprio` and critic, with standard `RPL-mjlab` scales (`base_ang_vel=0.25`, `joint_vel=0.05`, `terrain_height_scan=1.0`; `priv_base_lin_vel` unscaled).
   - Training terrains: `RPL-mjlab`-style `8 m × 8 m` (+ `1 m` connector, `2 m` central spawn pad) omni-directional obstacle-only square tiles (`stairs_up`, `stairs_down`, concentric `gap`, concentric `platform`, 25% each, 4 columns, no flat column) across 10 continuous curriculum rows (`riser ∈ [0.02, 0.20] m`, `platform ∈ [0.02, 0.40] m`, `gap ∈ [0.10, 0.75] m`, `max_init_terrain_level=0`), preserving Table II/III linear evaluation tracks.
   - Foothold placement: full `7 × 3` (`21`-point) windows at `4 cm` stride (`min_points_per_window = 21`); $r_{\text{th}} = 0.015\text{ m}$, $\eta_{\text{th}} = 0.95$, $h_{\min} = z_{\text{foot,liftoff}} - 0.55\text{ m}$, `forward_eps = 1e-4 m`, $s_{xz} = 0.05\text{ m}$, 2-step OR `contact_filt`, and forward-command gate `v_x_cmd >= 0.1 m/s` (`min_cmd_speed = 0.1`).

---

## 3. Package Structure & Proposed Changes

```text
CReF-mjlab/
├── pyproject.toml                       # uv project referencing local ../mjlab (editable) + mjlab.tasks entry point
├── uv.lock
├── README.md                            # Local smoke-test & remote GPU-server training instructions
├── docs/
│   ├── 2603.29452v1.pdf                 # Reference paper
│   └── IMPLEMENTATION_PLAN.md           # This plan
├── src/cref_mjlab/
│   ├── __init__.py
│   ├── assets/
│   │   ├── __init__.py
│   │   └── robots/g1/                   # Copied G1 URDF, STL meshes, LICENSE.Unitree, g1_model.json
│   ├── robots/
│   │   ├── __init__.py
│   │   └── g1.py                        # build_g1_spec(), make_g1_cfg(), native kinematics helper, sites & cam_front_depth
│   ├── sensors/
│   │   ├── __init__.py
│   │   └── depth_buffer.py              # 20 Hz sample-and-hold wrapper around mjlab CameraSensor
│   ├── terrains/
│   │   ├── __init__.py
│   │   ├── stairs.py                    # CReFStairsTerrainCfg (linear up/down + pyramid, metadata for Fig. 4)
│   │   ├── gap.py                       # CReFGapTerrainCfg (30..80 cm gaps with recessed floor)
│   │   ├── platform.py                  # CReFPlatformTerrainCfg (20..43 cm platforms)
│   │   └── config.py                    # Curriculum train grid + Table II Easy/Medium/Hard/OOD eval grids
│   ├── mdp/
│   │   ├── __init__.py
│   │   ├── actions.py                   # G1LowerBodyPdAction (15-DoF policy control + 14-DoF upper-body PD hold)
│   │   ├── observations.py              # proprio (54-d), depth (1x48x64), critic (244-d), priv_base_lin_vel (3-d)
│   │   ├── rewards.py                   # All 20 standard Table I terms + optional FCQR baseline
│   │   ├── foothold.py                  # GPU-vectorized Terrain-Aware Foothold Placement Reward (Eq. 17–23)
│   │   ├── commands.py                  # Velocity commands (standing + walking + forward)
│   │   ├── terminations.py              # Fall / tilt / out-of-bounds / timeout
│   │   └── curriculums.py               # Terrain difficulty curriculum
│   ├── rl/
│   │   ├── __init__.py
│   │   ├── config.py                    # CReFActorCfg, CReFPpoAlgorithmCfg, CReFRunnerCfg
│   │   ├── modules.py                   # DepthTokenizer, DepthCompressor, VelocityEstimator, CrossModalAttention,
│   │   │                                # GatedResidualFusion, ResidualMLPBlock, RecurrentFusion
│   │   ├── actor.py                     # CReFActorModel (rsl-rl 5.5.2, 3-tuple hidden state, ablations, ONNX)
│   │   ├── ppo.py                       # CReFPPO (joint PPO + unpadded velocity estimator L2 loss)
│   │   └── runner.py                    # CReFOnPolicyRunner (logging, ONNX export, checkpoint state)
│   └── tasks/
│       ├── __init__.py                  # Entry-point registering CReF-G1-{Full,NoCrossAttn,NoGRF,NoHighwayGate,FCQR}
│       └── g1_cref_env_cfg.py           # Training (4096-env server default + CLI override) & play/eval configs
├── scripts/
│   ├── benchmark_env.py                 # VRAM & FPS scaling benchmark
│   ├── eval_traversal.py                # Table II & Table III evaluation harness
│   ├── analyze_footholds.py             # Fig. 4 stair touchdown distribution & MAD/collision plots
│   └── analyze_highway_gate.py          # Fig. 6 highway gate behavior analysis plots
└── tests/
    ├── test_g1_robot.py
    ├── test_terrains.py
    ├── test_foothold_reward.py
    ├── test_rewards.py
    ├── test_cref_model.py
    └── test_env_and_ppo_smoke.py
```

### Key Integration Details

1. **Official `mjlab` Sensors**:
   - **Forward Depth (`cam_front_depth`)**: `mjlab.sensor.CameraSensorCfg(name="cam_front_depth", parent_body="robot/torso_link", pos=(0.15, 0.06, 0.02), quat=(0.701336, 0.092259, -0.092333, -0.700778), fovy=69.00, width=64, height=48, data_types=("depth",))` wrapped by a lightweight `DepthBuffer` enforcing the 20 Hz update cadence, remapping `mujoco_warp`'s `0.0` background miss to `d_max`, clamping to `[near_clip, d_max]`, and computing `D_t = raw / d_max - 0.5`.
   - **Critic Elevation Map $m_t$**: `mjlab.sensor.RayCastSensorCfg` attached to `pelvis`, `ray_alignment="yaw"`, `GridPatternCfg(size=(1.6, 1.0), resolution=0.1)`, `include_geom_groups=(0,)`.
   - **Foot-End Point Cloud (Foothold Reward)**: `mjlab.sensor.RayCastSensorCfg` attached to `(left_foot_center, right_foot_center)`, `ray_alignment="yaw"`, `GridPatternCfg` at `0.04 m` resolution (exact `4 cm` stride alignment for `Tensor.unfold` over `24 cm × 10 cm` windows), `include_geom_groups=(0,)`.
   - **Foot Contacts**: `mjlab.sensor.ContactSensorCfg` matching `^(left_ankle_roll_link|right_ankle_roll_link)$` vs. `terrain`, `reduce="netforce"` (global world frame).
2. **RSL-RL 5.5.2 Dual-Recurrent State Packing**:
   - `CReFActorModel.get_hidden_state()` returns `(h_gru, h_est, c_est)` — a 3-tuple of `(1, B, H)` tensors natively supported by `RolloutStorage._save_hidden_states` and `recurrent_mini_batch_generator`.
   - In batched PPO update mode (`masks is not None`), CNN encoders run on `(T * N_traj, 1, 48, 64)`, the Estimator LSTM and Policy GRU run over padded `(T, N_traj, ...)`, `last_vel_pred = unpad_trajectories(v_hat_padded, masks)` feeds `CReFPPO`'s auxiliary $\ell_2$ loss against `unpad_trajectories(obs["priv_base_lin_vel"], masks)`, and `unpad_trajectories(y_t, masks)` feeds the policy MLP head.

---

## 4. Verification Plan (Local Smoke Tests + Remote Server Readiness)

### Local Automated Tests (`uv run pytest`)
1. `tests/test_g1_robot.py`: SHA-256 URDF integrity, exact G1 nominal standing kinematics, 15-DoF action + 14-DoF upper-body PD hold, unobstructed `cam_front_depth` view (no torso/leg/arm clipping at nominal pose, forward downward gaze matching `[-Z]=[0.2588, 0, -0.9659]`), miss-to-`d_max` remapping, and 20 Hz update cadence.
2. `tests/test_terrains.py`: Raycast verification of exact stair riser/tread, gap width/recess depth, and platform height across training & OOD levels.
3. `tests/test_foothold_reward.py`: Analytic verification of forward gating (`0.5 * v_x`), PCA roughness/horizontality/recess filtering, liftoff-only candidate refresh, and touchdown `exp(-d_xz / s_xz)` scoring.
4. `tests/test_rewards.py`: Sign, magnitude, finiteness, and edge-case (zero-contact $\bar{z}^{\text{supp}}$, 0.2 s rolling single-foot window, stumble) tests for all 21 Table I reward terms.
5. `tests/test_cref_model.py`: Shapes (`proprio=54`, `action=15`, `critic=244`), gradient flow, step-by-step rollout vs. masked padded-batch numerical equivalence, hidden state reset on `dones`, all 4 ablation modes, and ONNX export + `onnxruntime` parity.
6. `tests/test_env_and_ppo_smoke.py`: End-to-end `ManagerBasedRlEnv` + `RslRlVecEnvWrapper` + `CReFOnPolicyRunner` multi-iteration CUDA training smoke test (e.g., `num_envs=64`, 5 iterations), checkpoint save/load, and eval script smoke run.

### Local Empirical Benchmark & Remote Server Launch
- Run `uv run python scripts/benchmark_env.py` locally to measure VRAM & FPS scaling and confirm zero NaNs / clean `cam_front_depth` renders.
- Document exact single-command remote GPU-server training (`uv run train CReF-G1-Full --env.scene.num-envs 4096 --agent.max-iterations 20000`) and evaluation commands in `README.md`.
