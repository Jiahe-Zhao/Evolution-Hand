# 11 石片嵌槽：AX50适配记录
更新：2026-12-01。状态：固定初态通过（原固定木柄、6 mm 截角防反插槽及 2.1 g 五边形石叶均保持原样未改）。

## 1. 纯物体 GPU 三对照探针（`object_probe.py`）
- `aligned`（正向自由落槽）：末帧角度误差 **0.004°**、深度 **6.069 mm**、中心误差 `0.001 mm`，连续合格保持 **2.871 s**；
- `reverse`（反向自由落槽）：末帧角度 `178.08°`、深度 **-0.658 mm**（<0，被截角块阻挡），保持 `0.000 s`；
- `rim`（搭边）：末帧深度 **0.068 mm**（<4.8 mm），保持 `0.000 s`。

## 2. AX50 左手完整取片、调向、嵌槽与释放（`inlay_v10_p68` / `seated_release.mp4`）
- **规划与控制**：复用 `pinch_candidate_v4.json` 对掌捏姿（`roll=0°` 时掌腕高出槽口 `80 mm`、三指外展零干涉）；`pinch` 阶段拇指提前 `0.12 s` 消除食指先碰踢偏，采用柔化软体接触（`KE=160, KD=0.70`）与恒定柔夹（`ALPHA=1.39`），运送段加入手腕反向俯仰补偿 `DPITCH=-0.68 rad` 与偏航补正 `DYAW=+0.16 rad`。
- **关键实测指标**：
  - 全程 `finite=true`（`3.60 s`），全程零错指接触（`max_other_finger_N = 0.0000 N`）；
  - 双末节同时接触抬升至 `max_z = 44.494 mm`（净抬升 **13.09 mm** >= 10 mm，`pinched_lift=true`）；
  - 持物期间最小方向误差 `7.54°`（抬升后持物最小 `16.35°`，下放释放后靠槽壁与截角自然落座对正）；
  - 最后一次手接触 `2.79 s`，完全脱手后连续满足全部终局阈值直至回合末 **0.66 s**（>= 0.50 s）；
  - 末帧方向误差 **0.051°**（<= 10°）、入槽深度 **6.016 mm**（4.8–6.5 mm）、水平中心偏差 **0.709 mm**（< 2.0 mm）。

- 证据：`outputs/nov20/ax50_inlay11/` 下 `seated_release.mp4`（`inlay_v10_p68.mp4`）、`curves.png`（`inlay_v10_p68_curves.png`）、`object_probe.json`、`verify_result.json`、`inlay_v10_p68_trace.csv`、`inlay_v10_p68_contacts.csv`。
- 脚本：`scripts/nov20/ax50_inlay11/` 下 `inlay_runtime.py`、`object_probe.py`、`run_inlay11.py`、`render_inlay11.py`。
