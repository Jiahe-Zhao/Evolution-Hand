# AX50 RigidTactile 19 薄卡分拣（五层独立薄刚体）验收记录（2026-12-03）

## 1. 场景与迁移配置
- **手部模型**：AX50 刚体触觉版 `ax50_rigid`（左手六轴腕、`particles=0`，`display_skin` 刚体凸包碰撞）。
- **物体与接触参数（1:1 沿用原 `scripts/nov20/card19.py`）**：
  - 5 张独立自由刚体薄卡（54 × 32 × 0.80 mm，两端各 2 mm 渐变锥边，单卡质量 ~1.83 g），初始层间间隙 0.02 mm，无胶合、无导轨、无冻结。
  - 实测求解器摩擦参数（`live_mu_info`）：`npair = 105`，卡间 `mu = 0.23`（高摩擦负控 `0.60`），桌卡 `mu = 0.72`，指卡 `mu = 0.95`。
- **求解器与控制要点**：
  - 使用 `SolverMuJoCo(use_mujoco_cpu=True, iterations=50, integrator='implicitfast', cone='elliptic', impratio=10.0)` 规避 `mujoco_warp` GPU 在 `0.8 mm` 超薄盒窄相上的凸网格伪冲量，并以 `2880 Hz`（`substeps=12`，接近 `ax50_rigid` 原生 `dt=0.00025 s`）消除显式腕部 PD 颤振。
  - 俯压食指指腹姿态（`yaw=60°, dp=20°, dr=-20°`，其余四指网格净空 `+17.8 ~ +92.8 mm`），前 `0.25 s` 静置标定重力下垂后精准对准顶卡上表面，事件触发 `0.35 s` 稳压后沿 `+X` 平滑抽离，末段抬手完全脱离。

## 2. 定量验真结果（固定初态范围）

### 2.1 纯物体静置探针（`object_probe.json`）
- 无手重力沉降 `2.0 s`（耗时 `10.93 s`）：`finite = true`，最大质心漂移 `0.231 mm`（`[0.037, 0.072, 0.115, 0.167, 0.231] mm`），水平漂移 `< 0.015 mm` — **PASS**。

### 2.2 正例（`slide_cpu_v25`，`mu_card = 0.23`，耗时 `94.79 s`）

| 卡片（底→顶） | 末帧沿 `+X` 位移 (mm) | 全程中心最大 3D 位移 (mm) | 全程外缘角点最大 3D 位移 (mm) |
|---:|---:|---:|---:|
| 1（底） | 0.111 | 0.115 | 0.117 |
| 2 | 0.112 | 0.146 | 0.159 |
| 3 | 0.113 | 0.213 | 0.243 |
| 4 | 0.113 | 0.581 | 0.586 |
| 5（顶） | **32.258** | **32.274** | **32.581** |

- 顶卡相对第 4 张净抽出：**`+32.145 mm`**（门控 `>= 30.0 mm`）— **PASS**
- 下层 4 张卡全程最大角点 3D 位移：**`0.586 mm`**（门控 `<= 5.0 mm`）— **PASS**
- 顶卡有载接触：`top_touched = true`（滑移中位法向力 `0.099 N`，`slide_contact_frac = 40.4%`）— **PASS**
- 末段至少 `0.25 s` 完全离手：`final_hand_free = true`（实际脱手静置 `> 1.0 s`）— **PASS**

### 2.3 高摩擦负控（`pairtest_mu060`，`mu_card = 0.60`，完全相同控制轨迹）
- 末帧沿 `+X` 位移：`[0.288, 0.809, 1.370, 4.060, 16.509] mm`
- 顶卡相对第 4 张净抽出：**`12.449 mm < 30.0 mm`**，`success = false`（与原 `hand_111` 负控 `14.43 mm` 物理表现一致）— **负控通过**。

## 3. 复现与产物
- 脚本：`scripts/nov20/ax50_card19/{card_runtime.py, object_probe.py, run_card19.py, render_card19.py}`
- 产物：`outputs/nov20/ax50_card19/{object_probe.json, slide_cpu_v25_metrics.json, pairtest_mu060_metrics.json, slide_cpu_v25.mp4, slide_cpu_v25_curves.png, slide_cpu_v25_frame.png}`
- 验证范围：固定初态物理正反例验证（不含弯曲、静电及跨初态泛化成功率）。
