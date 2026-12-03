# 12 往复研磨 — AX50 RigidTactile 迁移验证结果

- **日期**：2026-12-02
- **手部版本**：AX50 刚体触觉版（`ax50_rigid`，左手，六轴腕部，`particles=0`，俯抓自然姿态：`ROLL_DEG=25°`、拇指外侧 `-Y`、食指内侧 `+Y`、中/无名/小指自然微曲，单次 8.20 s 仿真耗时 **59.4 s**）
- **物体模型**：保持 `outputs/nov20/grind12/verified.xml` 原几何、质量（`142.6 g`）、三面匹配磨石与五段浅凹磨盘（184 × 90 mm，实时盘面摩擦系数 `0.34`），无焊接、滑轨或外加磨石驱动。
- **验证范围**：固定初态 3 周期 6 单程往复研磨与 5 内部换向窗口审计，不模拟粉末与磨损，不声称随机初态成功率。

## 1. 纯物体 GPU 静置探针（`object_probe.py`）

- 磨石质量 `142.6 g`（重力 `1.3989 N`），静置盘面总法向力 `1.4605 N`（前/后承载 `0.7146 / 0.7459 N`），接触凸包 `2828.3 mm²`，倾角 `0.0064°`，实时盘面摩擦系数 `0.34`。

## 2. AX50 刚体触觉正例（`grind_v1`）

- **控制策略**：采用 `ax50_rigid` 俯抓对跖捏合（`ROLL_DEG=25°`、`INDENT_MM=3.4`、`CAP_TH=0.85 Nm`、`CAP_IX=0.70 Nm`），仅写手部与六轴腕关节目标，依据实时 `sole*-bed*` 总法向力反馈调节腕高（目标 `FN_TARGET = 2.0 N`），按余弦行程（`STROKE_AMP = 66 mm`、`T_STROKE = 1.10 s`）完成 3 周期 6 单程。

| 周期 | 去程有效 / 实际 (mm) | 回程有效 / 实际 (mm) |
|---|---:|---:|
| 1 | 43.69 / 64.11 | 37.45 / 61.27 |
| 2 | 41.62 / 61.38 | 34.26 / 61.40 |
| 3 | 38.52 / 61.38 | 47.67 / 61.57 |

- **全段指标**：
  - `finite = true`，单程最小有效行程 **`34.26 mm >= 30 mm`**
  - 全段对指握持率 **`100.0%`**，有效样本占比 **`86.0%`**，零承载累计 `0.0100 s`
  - 有效样本盘面法向力范围 **`1.828–2.513 N`**（窗口 `[0.5, 5.0] N`），手-盘误触 **`0.0000 N`**
- **5 个内部换向窗口（±50 ms）审计**：
  - 全部 5 窗口 `ok = true`、零单边承载、零离盘；最大倾角 **`0.156°`**，工作面前后端最大垂直高差 **`0.162 mm`**，任一半面最低承载 **`0.785 N`**，最小接触凸包 **`870.0 mm²`**（阈值 `>= 10 mm²`）。
- **切向摩擦复核**：
  - 有效且 `|v_x| > 5 mm/s` 样本中，**`100.0%`** 的盘面切向力与磨石运动反向；切向合力中位 **`0.689 N`**；六程总摩擦耗散 **`0.2432 J`**。

## 3. 产物与复现

- 脚本：`scripts/nov20/ax50_grind12/{grind_runtime.py, object_probe.py, run_grind12.py, render_grind12.py}`
- 复现命令：
  ```bash
  /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python scripts/nov20/ax50_grind12/run_grind12.py
  /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python scripts/nov20/ax50_grind12/render_grind12.py grind_v1
  ```
- 输出：`outputs/nov20/ax50_grind12/{grind_v1.mp4, grind_v1_curves.png, grind_v1.csv, grind_v1_traj.npz, grind_v1_summary.json, object_probe.json, verify_result.json, RESULTS.md}`
