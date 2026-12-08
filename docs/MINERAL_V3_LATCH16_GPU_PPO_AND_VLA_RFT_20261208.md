# Mineral v3 场景 16（拨闩开盖）：全 GPU 批量 PPO 与轻量 VLA 在线 RFT 探索报告

**日期**：2026-12-08  
**分支**：`mineral-v3-gpu-ppo-vla-rft-20261208`（基于 `origin/codex/ax50-hand-vnext-20261205` `e529c9c`）  
**硬件环境**：`100.81.86.51`（1× RTX 4090 48 GB / 128 SM，28 核 CPU，31 GiB RAM）  
**手部配置**：`PrototypeHand(side="left", wrist="six_axis", coordination="pip_dip", pip_dip_ratio=0.65, mcp_lateral=True, finger_profile="anthro_v1", collision_surface="mineral_v3")`

---

## 一、全 GPU 批量 PPO 演进（V1 → V2.2，21.6 → 26,915 ctrl-steps/s）

代码目录：`scripts/hand_vnext/rl_latch16_gpu/`（`env_gpu.py`, `env_gpu_v2.py`, `train_ppo_gpu.py`, `train_ppo_gpu_v2.py`, `eval_and_render_v2_2.py`）

### 1. 架构与效率对比

| 版本 | 并行世界 `N` | 物理控制与子步 | 观测维度 | 吞吐 (ctrl-steps/s) | 显存 (VRAM) | GPU 功耗 | 备注 |
|---|---:|---|---:|---:|---:|---:|---|
| 旧 6 进程基线 | 6×1 | 显式 PD, 80 子步 (4000 Hz) | 144 (CPU 触觉) | 21.6 | 4.4 GiB | ~80 W | 启动开销空转 |
| **V1** | 1024 | 显式 PD, 80 子步 + CUDA Graph | 121 (无触觉) | 5,100–6,170 | 4.42 GiB | 245 W | 240×–285× 提速 |
| **V2** | 2048 | **隐式 PD (`implicitfast`)**, 20 子步 (1000 Hz) | **153 (含 32D GPU 触觉)** | 26,452–54,035 | 7.67 GiB | 275 W | 1,240×–2,500× 提速 |
| **V2.2（最终）** | **2048** | 隐式 PD 20 子步 + 全子步 GPU 物理审计 | **153 (含 32D GPU 触觉)** | **26,915** | **7.66 GiB** | **275 W** | 严格 `PASS` 突破 |

### 2. 关键工程与算法迭代
- **V1 → V2**：改用 MuJoCo 原生隐式 PD（`JointTargetMode.POSITION` + `implicitfast`，20 子步）+ 单 Warp kernel 在 CUDA Graph 内零拷贝汇总 32D 触觉与子步峰值 `pen_mm`/`self_N` + 删掉每步角度停留奖消除 Reward Farming。`SR` 达 `99.3%`、`self = 0.08 N`，但 `pen = 8.23 mm`（`PASS = 0%`）。
- **V2 → V2.1**：3 档精度复测（20/40/80 子步穿透均为 `10.25–10.63 mm`）证明穿透是策略钻奖励漏洞（食指指尖 `link_2_3` 硬扎薄箱盖 `lid`）而非隐式 PD 误差；加入违约步清零正奖 + 腕部步幅收敛至 `10 mm/步` + `1.2 mm` 早停，将穿透压至 `0.78–0.80 mm`、`unl = 85%`，但早停过脆导致阶段 2 停在 `lid = 0.0°`。
- **V2.1 → V2.2**：早停放宽至 `2.0 mm`（仍保持 `>0.8 mm` 清零正奖与 `≤0.8 mm` 严格 `PASS` 门槛）+ 阶段 2 对齐盖子前唇勾点 `LID_LIP` + `lid > 3°` 撬开里程碑奖 `+8.0`。训练 400 轮（Iter 701–1100，~15 分钟）后在线 `PASS` 冲至 **`84.2%`**。

### 3. 独立 64 种子确定性验收（`ckpt_iter1100.pt`, `seed=20261208`）

| 验收物理精度 | 解闩率 `unl` | 任务成功 `SR` | **严格物理通过率 `PASS`** | 均值穿透 (P95) | 自碰撞 | 插销 / 盖角 | 平均时长 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dt=1.0 ms`（20 子步, `iter=10`） | 100.0% | 100.0% | **98.4% (63/64)** | 0.40 mm (0.70 mm) | 0.18 N | 27.5 mm / 98.7° | 0.67 s |
| **`dt=0.25 ms`（80 子步, `iter=50`, 4000 Hz）** | **100.0%** | **100.0%** | **98.4% (63/64)** | **0.39 mm (0.53 mm)** | **0.18 N** | **26.1 mm / 98.9°** | **0.67 s** |

- 20 子步隐式 PD 训出的策略**零样本无损迁移到 4000 Hz 验收器**。
- **局限**：纯 RL 为追求快速得分演化出 0.67 s 急甩动作，不适合直接用作 VLA 的 SFT 示范。

---

## 二、轻量 VLA 部署与仿真在线 RFT（Chunk-GRPO）探索

代码目录：`scripts/hand_vnext/vla_rft_latch16/`（`fast_render.py`, `smolvla_model.py`, `collect_natural_demos.py`, `train_vla_sft_rft.py`）

### 1. 系统架构与硬件实测
- **视觉渲染（`fast_render.py`）**：`MUJOCO_GL=egl` + `mujoco.Renderer(224×224)` 硬件 GPU 渲染，实测 **`536.9 FPS`**。
- **轻量 VLA（`smolvla_model.py`）**：本地加载 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`（`508.3M` 总参数，`bfloat16`，冻结视觉编码器与底层 LLM，微调 Connector + 末 2 层 LLM + 本体/触觉融合 + 8 步随机高斯动作块头 `H=8 × 27D`，共 `32.26M` 可训练参数）。
- **自然示范数据（`collect_natural_demos.py`）**：基于 `run_mineral_v3_latch.py` 自然路点规划器加初始位姿域随机化（腕部 `±10 mm / ±0.025 rad`、手指 `±0.03 rad`），7.2 秒采集 **64/64 条**优雅自然轨迹（3.4 s，`self=0.00 N`，共 `5,440` 个视觉+触觉+动作块样本）。
- **硬件资源利用率突破**：
  - SFT 阶段（`batch=32`，800 步仅 **92 秒**）：GPU **`99%`**，显存带宽 **`50%`**，**功耗直冲 `432.7 W / 450 W`**（真正打满 4090 Tensor Core！），显存 `4.79 GiB`；
  - 在线 Chunk-GRPO RFT 阶段（每轮 32 条实时渲染闭环轨迹 `4 组 × G=8` + GRPO 反向更新 + KL 锚定参考策略 + SFT 锚定）：**每轮仅需 `8.0 – 9.1 秒`**，显存 `7.04 GiB`。

### 2. 三轮原型实验与关键发现

| 迭代 | 关键改动 | SFT 评估（32 独立种子） | Online RFT 现象与诊断 |
|---|---|---|---|
| **v1** | 预测 8 步增量动作 `delta_act`，SFT 220 步 | `unl=3.1%, SR=0%` | 开环增量漂移 + SFT 欠拟合；无正样本时 GRPO 仅优化 `-pen - self` 趋向避碰 |
| **v2** | 改用标准 VLA **块相对目标角** `q_target(t+k)-q(t)`，SFT 800 步 (`mse=4e-6`) | `unl=15.6%, SR=0%` | 单步诊断定位出 **Causal Confusion**：`obs` 含 `time_left` 时钟，模型背了开环时钟在 `t=1.6s` 未碰插销就提前撤回 |
| **v3** | 屏蔽 `time_left` 与 `cur_target_can`，强制纯视觉+本体+触觉闭环 | `unl=18.8%, pen=0.635mm, self=0.885N, SR=0%` | 解闩与物理合规明显改善，但单帧观测在“去程/回程”重合处仍有状态歧义，导致完整 2 阶段 `SR` 尚未起跳 |

### 3. 下一步突破 VLA SFT → RFT 正向增益的 3 个关键改进
1. **消除单帧状态歧义（最关键）**：给 VLA 加入 **4 帧历史本体/动作堆叠**（或轻量化时序状态 / 子阶段语言指令切换：“先推插销” → “再勾箱盖”），先把自然轨迹 SFT 基准拉到 **`60%–90% SR`**；
2. **Flow Matching / Diffusion Action Head + ReinFlow**：替换单峰高斯头以更好拟合多模态自然轨迹，再接入 ReinFlow / Chunk-GRPO；
3. **验证 SFT → RFT 正向增益**：一旦 SFT 基准具备 `>40%` 自然成功率，每个 GRPO 组内将同时包含成功与失败样本，即可在保持 3.4 s 优雅动作的前提下将严格物理 `PASS` 率推向 `90%+`。

---

## 7. VLA v5 → v6 Breakthrough & Per-Chunk Online RFT (2026-12-08 Update)

### 7.1 Root Cause of v1–v5 Closed-Loop Divergence ()
Open-loop vs closed-loop per-dimension attribution on  (v5) revealed:
- Open-loop demo error was only **** ().
- At closed-loop contact (), instantaneous joint velocity spikes (, indices 31–61), raw tactile impulses (, indices 121–152), and near-constant finger joints were divided by , exploding to ** OOD** and corrupting the MLP hidden state. Replacing only  with demo  immediately restored  accuracy.

### 7.2 VLA v6 Clean Observation + Noise-Injected SFT ()
- **Clean 94D/frame × 4-frame history ()**: dropped noisy  (4-frame  history already encodes smooth velocity), bounded tactile via , and floored .
- **Data & Augmentation**: 192/192 randomized natural demos collected in  ( samples) + DART  Gaussian observation noise during SFT (1200 steps, ,  VRAM).
- **Deterministic 32-seed Eval ()**:
  - , ** (31/32)**, , ,  graceful motion.
  - Only remaining gap:  (), inherited from the natural waypoint demos ().

### 7.3 Online RFT Comparison: Episode GRPO (Unfrozen LLM) vs Per-Chunk Credit Assignment (Frozen VLM)
- **Bug Fix**:  previously clamped  (), causing 25 Hz jitter during RFT rollouts. Relaxed to  with surgical exploration .
- **Unfrozen LLM + Episode-Level GRPO ( params, 30 rounds)**: Episode scalar smeared local  contact penetration across all 40 chunks;  drifted to , eroding  from .
- **Frozen VLM + Per-Chunk Credit Assignment GRPO ( head params, 40 rounds, ~9.8 s/round)**:
  - Cached frozen VLM features; assigned penetration penalty () strictly to the offending chunk and its preceding chunk (), while retaining terminal  credit.
  - ** remained locked at ** across all 40 rounds (zero collapse).
  - **Best Checkpoint (, )**: **,  (32/32)**,  (up from  baseline),  (down to  at rnd 15, best rollout  self-contact).
