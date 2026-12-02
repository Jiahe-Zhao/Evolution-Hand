# AX50 缓和闭合与抬升：通过视频（2026-12-02）

本轮按用户要求，以实际跑出并导出一段合格视频为交付，不要求先完成全部扰动回归。仍严格使用停腕后连续 10 s、真实底部净空、无外部支撑、双指接触及原 0.8 mm 穿透上限；没有修改手型、碰撞过滤、摩擦、质量或力矩上限。

## 调整

保留已补全的 153 组手内避碰约束和 elliptic100。新增可配置穿透干预/释放阈值及最大闭合速率，本次分别使用 0.72/0.68 mm 和 0.5 mm/s（旧值 0.74/0.70 mm、1.5 mm/s）；抬升轨迹时间从 3 s 改为 4 s。全局默认值保留，避免把两组验证当成全范围结论。干预阈值不是实际穿透的绝对上界，最终仍按 0.8 mm 保护停机。

## 两组真实物理结果

| 指标 | 左手 x+0.5 mm、yaw+3° | 右手原姿态 |
|---|---:|---:|
| 停腕后连续无支撑持握 | 10.01 s | 10.01 s |
| 全程最大石子接触穿透 | 0.7390 mm | 0.7249 mm |
| 采样自碰撞峰值 | 0 N | 0 N |
| 持握期间最大外部支撑 | 0 N | 0 N |
| 持握期间最小底部净空 | 1.815 mm | 0.464 mm |
| 最小拇指/食指接触力 | 0.654/0.645 N | 0.651/0.650 N |
| 末帧手对石子向上力 | 0.49050 N | 0.49027 N |
| 六轴腕目标峰峰变化 | 全零 | 全零 |

状态数值均有限，终局判据实际通过。实际腕仍为 PD 驱动，并非焊死。仍有缓慢下滑，右手余量较小；未验证 30 s 或全部扰动。这是两组定点复测，不是总体成功率。

导出左手偏移组，因为它正是前轮会自碰撞、之后会穿透停机的工况；本次确实通过。视频来自本次保存的 Newton 物理位姿和接触记录，包含接近、夹紧、抬升、停腕持握全过程，2 倍慢放；红/青标记为实际双指接触点及力，绿点为石子质心。不是动画合成的成功，也没有裁掉失败阶段。原始视频路径：outputs/rigid_pebble_1130/left_antipodal_10mm_grip0.75_gentle_xp.mp4。

## 复现

```bash
python scripts/rigid_pebble/run_antipodal.py --side left --plan-name com0 --solver-profile elliptic100 --grip-target .75 --lift-seconds 4 --post-gate-seconds 30 --maintain-force .525 --max-indent-mm 4 --stationary-hold --hold-seconds 10 --guard-trigger-mm .72 --guard-release-mm .68 --closure-rate-mm-s .5 --stone-dx-mm .5 --stone-yaw-deg 3 --run-label gentle_xp
python scripts/rigid_pebble/render_antipodal.py --side left --grip-target .75 --run-label gentle_xp
```

右手复现将 side 改为 right、去掉石子扰动、标签改为 gentle_nominal。原脚本默认仍可渲染双手，本轮新增 --side 单手导出支持。审计及逐组 CSV/result.json 见 [gentle_20261202](evidence/rigid_pebble/gentle_20261202/)。几何和保护逻辑测试、脚本编译、git diff --check 均通过；旧失败记录不覆盖。
