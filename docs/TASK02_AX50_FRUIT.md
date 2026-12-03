# 02 枝上采果：AX50适配记录（含实体物理果柄）
更新：2026-11-29。当前状态：已完成刚性实体物理果柄建模与双指对捏采摘闭环；物理果柄版 `tap_phys` 负控已 100% 通过；`pick_phys22_h12` 已实现零扰动接近 → 不提前断柄捏合 → 下拉 `1.46 s` 轴向 `0.4509 N` 拔断实体果柄 → 悬空稳持至结束（`2.45 s`，全程 `ext=0, finite=true`）。

- **实体物理果柄升级**：在枝条锚点 `[-0.093, 0.003, 0.127]` 挂接独立刚体胶囊 `stem`（长 28 mm、半径 1.8 mm、1.2 g），带双轴万向节（`stem_rx / stem_ry`，刚度 `0.004 N·m/rad`、阻尼 `0.0012`、armature `0.0002`）与真实刚体/软体碰撞；果柄底端与果实顶部以 `k=120 N/m, c=0.15 N·s/m` 全 3D 键合（限幅 `2.0 N`），仅在沿果柄轴向拉伸张力达 `0.45 N` 时不可逆断开，断后刚体果柄自然垂挂于枝条。
- **FK 标定与对捏规划**：
  - 复用 `pinch_candidate_v4.json` 对掌捏姿（`thumb_axial=-1.45`），绕果心旋转 `yaw=+45°`、倾转 `+55°` 使手腕位于 `+X` 空旷侧；
  - 中/无名/小指设为伸直微外展（`arch=-0.16, flex=0/0/0`），经 Newton FK 实测距果实 `51.6 mm` 零干涉，手位停在精确 `target_mount`（`-85 mm`）时双指腹中点误差 `(0, 0, 0) mm`；
  - 接触段采用柔化软体接触（`ke=250, kd=0.60, dt=50 µs`），`pinch` 阶段合拢至 `ALPHA=0.96`（不提前拉断果柄），`pull_down` 阶段收紧至 `ALPHA_HOLD=1.15` 并在断柄后（`t>=1.55s`）追加食指末节轻勾 `TIP_HOOK=+0.12 rad`。
- **`tap_phys` 物理果柄负控（已通过）**：全程有限（`1.50 s`），拇指/食指真实接触峰值 `0.882 / 2.509 N`（>0.01 N），果柄轴向张力峰值 `0.215 N`（<0.45 N），`attached_end=true`，`ext=0`。
- **`pick_phys22_h12` 物理果柄正例（候选通关版）**：
  - 全程有限（`2.45 s`），`approach` 阶段果实纹丝不动（`z=82.0 mm, oth=0.00 N`）；
  - `pull_down` 阶段 `t=1.46 s` 轴向张力达 `0.4509 N` 干脆断柄（`attached_end=false`）；
  - 断柄后下拉 25 mm 悬空稳持整整 **0.99 s**（`1.46–2.45 s`），全程 `external_contacts == 0`；
  - 末段 0.50 s 窗口指标：`[1.90..2.40s]` `min_thumb_N=0.493 N`、`min_index_all=0.361 N`、`slip=2.88 mm`；`[1.95..2.45s]` `min_thumb_N=0.272 N`、`min_index_all=0.189 N`、`slip=3.51 mm`（距严格 `<2.0 mm` 与末段 `index_distal>0.01 N` 仍有轻微 `-Y` 蠕滑）。

- 证据：`outputs/nov20/ax50_fruit02/` 下 `pick_phys22_h12.mp4`、`pick_phys22_h12_curves.png`、`tap_phys.mp4`、`tap_phys_curves.png` 及对应 `*_trace.csv`、`*_contacts.csv`、`*_summary.json`。
- 脚本：`scripts/nov20/ax50_fruit02/` 下 `fruit_runtime.py`、`run_fruit02_phys.py`、`render_fruit02.py`。
