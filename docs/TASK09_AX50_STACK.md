# 09 不规则石料定向堆放 — AX50 RigidTactile 迁移验证结果

- **日期**：2026-12-02
- **手部版本**：AX50 刚体触觉版（`ax50_rigid`，左手，六轴腕部，`particles=0`，MuJoCo GPU 椭圆摩擦锥 `cone='elliptic', impratio=10.0`，俯抓三指精密捏持 `ROLL_DEG=20°`，单次 4.60 s 仿真耗时 **33.1 s**）
- **物体模型**：保持 `outputs/nov20/stack09/stack09.xml` 原上石（`4.07 g`，20 × 12 × 9 mm）与底石（`46.22 g`，40 × 28 × 23 mm）几何、质量、共面接触片及石间/石地接触对（`mu = 0.90`），无吸附或锁定。
- **验证范围**：固定取料台初态与单次完整抓放验证，不声称随机初态成功率。

## 1. 纯物体 GPU 探针对照（`object_probe_rigid.py`）

| 试次 | 连续合格稳定时长 (s) | 终态倾角 (°) | 相对中心高度 (mm) | 水平偏心 (mm) | 结论 |
|---|---:|---:|---:|---:|---|
| `face`（正面居中释放） | 1.99 | 0.002 | 13.986 | 0.000 | 通过（>=1.0 s） |
| `edge`（立边释放） | 0.00 | 92.655 | 15.502 | 1.174 | 通过（0 s） |
| `miss`（偏离释放） | 0.00 | 42.568 | -4.207 | 28.996 | 通过（0 s） |

## 2. AX50 刚体触觉正例（`elliptic_v1`）

- **抓取策略**：针对 `4.07 g` 薄石（转动惯量极小且顶部带斜肩），采用 `ax50_rigid` 俯抓三指精密捏持（拇指外侧 `-Y`，食指+中指并排内侧 `+Y` 形成双点防翻支撑，手腕平动+三指联合 IK 求解），配合 MuJoCo GPU 标准 `elliptic10`（`cone='elliptic', impratio=10.0`）消除轻刚体数值蠕滑。
- **关键指标**：
  - `finite = true`，单次墙钟耗时 `33.1 s`
  - 拇指（`link_1_2`）+ 食指（`link_2_3`）同时接触时最大抬升：**`18.96 mm`**（阈值 `> 10 mm`）
  - **`2.72 s`** 捏持中上石已接触底石，**`3.22 s`** 为最后一次手接触（满足 `land < last`，非空中抛落）
  - 完全脱手后连续稳定至回合末：**`1.380 s`**（阈值 `>= 1.0 s`）
  - 底石全程最大三维位移：**`0.909 mm`**（阈值 `<= 10.0 mm`）
  - 终态指定面法向偏差 **`0.006°`**（`<= 10°`），相对中心高度 **`13.985 mm`**（`14 ± 1.5 mm`），水平偏心 **`5.978 mm`**（`< 11 mm`）
  - 最后 1.0 s 上石最大平移 **`0.0005 mm`**（`<= 1 mm`），最大角漂移 **`0.0002°`**（`< 1°`）

## 3. 产物与复现

- 脚本：`scripts/nov20/ax50_stack09/{stack_rigid_runtime.py, object_probe_rigid.py, run_stack09_rigid.py, render_stack09_rigid.py}`
- 复现命令：
  ```bash
  TAG=elliptic_v1 ROLL_DEG=20 LIFT_Z=0.022 OPEN_MM=5.0 INDENT_MM=2.2 CAP_TH=0.45 CAP_IX=0.28 DX_GRASP=0.0000 DZ_GRASP=-0.0005 PLACE_Z=0.0274 \
    /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python scripts/nov20/ax50_stack09/run_stack09_rigid.py
  /home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python scripts/nov20/ax50_stack09/render_stack09_rigid.py elliptic_v1
  ```
- 输出：`outputs/nov20/ax50_stack09/{elliptic_v1.mp4, elliptic_v1_curves.png, elliptic_v1.csv, elliptic_v1_traj.npz, elliptic_v1_summary.json, object_probe_rigid.json, verify_result.json, RESULTS.md}`
