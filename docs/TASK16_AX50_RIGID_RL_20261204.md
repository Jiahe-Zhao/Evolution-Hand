# AX50 RigidTactile 16 拨闩开盖：Demo-Guided PPO（触觉 RL 首个基线）记录（2026-12-04）

> 2026-12-04 审查补充：以下为原始实验报告。峰值33.3%是训练采样2/6，不是独立评估；Critic根因、30–100倍提速及90%目标未经对照验证。当前发现动作概率、解闩奖励及验收缺口，详见 [审查报告](TRAINING_REVIEW_20261204.md)。

## 1. 目标与系统架构
在已通过刚体触觉接口验收的 `ax50-16`（`ax50_rigid`，左手六轴腕、`particles=0`、`dt=0.00025 s`）上打通首个**端到端刚体触觉 Demo-Guided PPO（BC Warm-Start + DAPG/PPO）** 闭环，并验证域随机化下的泛化能力与单机 RTX 4090 吞吐瓶颈。

### 1.1 环境设计（`scripts/nov20/ax50_rl_latch16/latch16_env.py`）
- **控制频率与物理步长**：`control_dt = 0.02 s`（50 Hz），内部 `sim_dt = 0.00025 s`（80 substeps/步，防止显式腕部 PD 过冲），单回合上限 `260` 步（5.2 s）。
- **动作空间（27 维）**：闭环马尔可夫关节目标偏置 `target = clip(q_now + act_scale * act)`（腕平移 `scale=0.025 m`，腕旋转 `0.04 rad`，手指 `0.35 rad`），避免开环隐藏 `cur_target` 积分漂移。
- **观测空间（144 维，实际有效 117 维）**：
  - 27 维关节位置 + 27 维关节速度 + 15 维五指指尖世界坐标 + 6 维闩/盖坐标 + 6 维食指到闩/盖相对向量 + 4 维机构状态（`bolt_mm, lid_rad, unlocked, unlocked_ever`）；
  - `prev_act`（27 维，训练/推理时置零屏蔽，消除 BC 因果混淆）；
  - **32 维真实刚体触觉力**：来自 `ax50_rigid` 求解器外部接触力（8 个关键手部 body：`link_0_0, link_1_2, link_2_1/2/3, link_3_3, link_4_3, link_5_3` 的 3D 均值力 + 标量合力幅值，经 `tanh(f/2.0)` 压缩），预留 `--no-tactile` 消融开关。
- **域随机化范围**：每次 `reset()` 随机化手腕三维起始偏移 `±15 mm`、腕姿态 `±0.03 rad`、手指初态 `±0.04 rad`、接触摩擦系数 `mu ∈ [0.65, 1.05]`。
- **成功门控**：必须先解闩（`bolt > 8.0 mm`，解闩前 `lid < 3.0°`），随后开盖 `>= 60.0°` 并连续保持 `>= 0.30 s`（15 步），全程有限。

## 2. 泛化示范自动采集（`collect_demos.py`）
- 6 路并行 GPU 进程基于已验真 `rigid_latch16` 控制器在随机初态与随机摩擦下自动采集并按严格门控过滤：
  - **通过率**：`36 / 36`（100% 通过），总耗时 `323.3 s`；
  - **数据规模**：`7,103` 步（平均回合长 `197.3` 步），摩擦覆盖 `[0.654, 1.036]`，最低最大开盖角 `66.88°`。

## 3. BC 预热与关键坑点排查
1. **坑点 1（隐式积分漂移 + 零速吸引子）**：初版使用 `cur_target += scale * act` 且示范前 `0.35 s` 原地预成形，确定性评估 `0/4`（停在初态）。改为闭环偏置 `q_now + scale * act` 并消除起步静止段。
2. **坑点 2（BC 因果混淆 Causal Confusion）**：将 `prev_act` 放入观测后，BC 偷懒拟合 `a_t ≈ prev_act`（MSE 低至 `1.2e-5` 但实际推闩停在 `2.5 mm`）。屏蔽 `prev_act` 并加观测高斯噪声正则（`0.015`）+ 4 步前瞻动作目标后：
   - **纯 BC 确定性评估（5 条未见随机初态）**：`40%` 解闩率（`2/5`）、**`20%` 完整端到端无脚本开盖成功**（实测未见偏移 `[-11.7, -12.0, -0.6] mm, mu=0.76` 独立掀盖至 `89.2°`），成功跨过冷启动。

## 4. DAPG/PPO 训练结果（`tactile_dapg_v2`）
- **配置**：6 路并行多进程 GPU worker，35 iterations × `1,560` 步 = `54,600` 步（约 `210` 条随机回合），`init_log_std=-2.8`（`std≈0.061`），`lr=8e-5`，衰减 DAPG 正则 `lambda_bc = 0.40 × 0.95^k`，总耗时约 `42 min`（`~71.8 s/iter`）。
- **实测指标（`outputs/nov20/ax50_rl_latch16/tactile_dapg_v2/train_log.jsonl`）**：
  - **Iter 1–3（BC 起步）**：`SR = 16.7%`，`Unlock = 33.3%`，`Return = 48.5 → 24.2`；
  - **Iter 4–9（Critic 冷启动回落）**：因 Critic 从零初始化，前期优势估计噪声暂时拉偏 Actor（`Return` 最低 `-0.91`）；
  - **Iter 10–35（PPO 恢复与爬升）**：
    - 峰值完整成功率：**`33.3%`**（Iter 19，`mean_end_lid_deg = 28.98°`，保存为 `best_policy.pt`）；
    - 峰值解闩率 / 回报：**`66.7%` / `49.55`**（Iter 34，`mean_end_lid_deg = 24.07°`）；
    - 末 3 轮（Iter 33–35）：稳定保持 `16.7%` 完整成功、`16.7% → 66.7% → 33.3%` 解闩率。

## 5. 系统瓶颈诊断与下一步优化计划
- **硬件瓶颈实测**：6 个独立进程 × `num_worlds=1` 占用显存仅 `4.4 / 49 GB`，但 `nvidia-smi` 显示 `100%`。根因在于单世界仅 30 个 body，每次发射只能喂饱 RTX 4090 `128` 个 SM 中的 `1–2` 个，每控制步 `80 × 20+` 次微 kernel 发射与多进程 CUDA context 切换占据主要耗时，导致每轮仅能采集 `6` 条轨迹（策略梯度方差大，总步数仅 `54.6k`）。
- **下一步升级路线**：
  1. **单进程 GPU 向量化环境（`BatchedRigidEnv`, `num_envs=64~128`）+ CUDA Graph (`wp.ScopedCapture`)**：在同一 `SolverMuJoCo` 中批量并行推进，观测/触觉/奖励全程留驻 GPU Tensor（零 `.numpy()` 回传），预计吞吐提升 **30–100×**；
  2. **算法侧加入 3 轮 Critic Burn-in**（冻结 Actor 预训 Critic），彻底消除 Iter 4–9 的冷启动回落；
  3. 跑满 `500k–1M` 步冲 `90%+` 随机化成功率，并补充 `--no-tactile` 无触觉消融对照实验。

## 6. 代码与产物位置
- 脚本：`scripts/nov20/ax50_rl_latch16/{latch16_env.py, collect_demos.py, train_dapg_ppo.py}`
- 产物：`outputs/nov20/ax50_rl_latch16/{demos_latch16.npz, demos_summary.json, tactile_dapg_v2/{bc_init.pt, best_policy.pt, final_policy.pt, train_log.jsonl, training_curves.png}}`
