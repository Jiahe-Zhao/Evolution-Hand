# 10 骨珠穿杆 — AX50 RigidTactile 迁移验证结果

- **日期**：2026-12-02
- **手部版本**：AX50 刚体触觉版（`ax50_rigid`，左手，六轴腕部，`particles=0`，俯抓自然姿态：`ROLL_DEG=25°`、拇指外侧 `-Y`、食指内侧 `+Y`、中/无名/小指微曲收拢，单次 2.80 s 仿真耗时 **16.1 s**）
- **物体模型**：保持 `outputs/nov20/bead10/bead10.xml` 原几何、质量、12 凸扇段贯通孔与固定圆杆（直径 3.20 mm、露出 17 mm，最窄单边径向间隙 1.298 mm），无吸附或触发器。
- **验证范围**：固定杆外取料台初态（`[-0.093, 0.003, 0.0332]` m，`yaw = 0.20 rad`），不声称随机初态成功率或连续时间碰撞检测。

## 1. 纯物体 GPU 探针（`object_probe.py`）

| 试次 | 终态深度 (mm) | 终态壁间隙 (mm) | 终态倾角 (°) | 末 0.5 s 漂移 (mm) | 结论 |
|---|---:|---:|---:|---:|---|
| `aligned`（正向重力释放） | 12.000 | +1.298 | 0.000 | 0.000 | 通过（>=10 mm） |
| `guide0`（0° 姿态夹具） | 12.000 | +1.298 | 0.000 | 0.000 | 通过（>=10 mm） |
| `guide35`（35° 偏斜夹具） | 3.989 | -1.160 | 33.871 | 0.000 | 通过（受阻 <10 mm 且漂移 <0.5 mm） |

## 2. AX50 刚体触觉正例（`bead_hand`，俯抓自然姿态）

- **抓取策略**：采用 `ax50_rigid` 专用对跖刚体指腹捏合姿态（`antipodal_com0_left.json` 衍生 1D 对跖开合族，`dot(n_th, n_ix) = -0.9884`），手腕抬高 `ROLL_DEG = 25°` 从正上方俯抓（拇指外侧 `-Y`、食指内侧 `+Y`，闲置三指 `arch=-0.16` 自然微曲 `[0.45, 0.55, 0.45]`）；力矩上限 `thumb = 0.55 Nm`、`index = 0.40 Nm`，摩擦系数 `mu = 0.90`；抓取偏置 `DX_GRASP = +0.5 mm`、`DZ_GRASP = +2.2 mm`、`LIFT_Z = 25 mm`、`ROD_DX = +0.5 mm`、`ROD_DY = +0.8 mm`。
- **关键指标**：
  - `finite = true`，单次墙钟耗时 `16.1 s`
  - 拇指（`link_1_2`）+ 食指（`link_2_3`）双指捏持最大抬升：**`23.689 mm`**（阈值 `> 10 mm`）
  - 全程连续双指捏持不脱手，终态 `end_held = true`（`thumb_N = 0.595 N`，`index_N = 0.605 N`），其余手指接触全程 **`0.000 N`**
  - 终态穿入深度：**`12.000 mm`**（满孔长，阈值 `>= 10 mm`），终态倾角 **`0.016°`**，孔杆对中偏差 `(+0.167, -0.100) mm`，终态壁间隙 **`+1.106 mm`**
  - 8x 线性位置 / Slerp 球面旋转插值防侧穿复核：孔杆重叠阶段最小保守壁间隙 **`+0.0332 mm > 0`**

## 3. 产物与复现

- 脚本：`scripts/nov20/ax50_bead10/{bead_runtime.py, object_probe.py, run_bead10.py, render_bead10.py}`
- 复现命令：
  ```bash
  TAG=bead_hand ROLL_DEG=25 LIFT_Z=0.025 OPEN_MM=4.5 INDENT_MM=3.2 CAP_TH=0.55 CAP_IX=0.40 DX_GRASP=0.0005 DZ_GRASP=0.0022 ROD_DX=0.0005 ROD_DY=0.0008 \
    /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python scripts/nov20/ax50_bead10/run_bead10.py
  /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python scripts/nov20/ax50_bead10/render_bead10.py bead_hand
  ```
- 输出：`outputs/nov20/ax50_bead10/{bead_hand.mp4, bead_hand_curves.png, bead_hand.csv, bead_hand_traj.npz, bead_hand_summary.json, object_probe.json, verify_result.json, RESULTS.md}`
