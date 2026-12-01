# 左右手小扰动重复验证（2026-12-01）

使用已验证的 clearance_depth_v1 与 elliptic100；原手型、50 g 石子、mu=0.9、0.75 N 目标夹力、0.8 mm 穿透门槛不变。每手 5 组：原姿态，加 x=±0.5 mm 与 yaw=±3°，以及 y=±0.5 mm 与 yaw=∓3°。右手的 y 和 yaw 按镜像取反；全部实际初态都独立核验，不只记录请求参数。位置和朝向同时扰动，不能据结果分离两者各自影响。

每组一次独立启动，两个进程并行；这 10 个固定测试点不是随机总体成功率。进入下一阶段的预定门槛为 10/10 通过 10 s，然后自动运行左右手 30 s。

| 手 | 工况 | 通过 | 最长停腕持握(s) | 最大穿透(mm) | 分类 |
|---|---|---|---:|---:|---|
| left | nominal | True | 10.01 | 0.7713 | passed_10s |
| right | nominal | True | 10.01 | 0.7443 | passed_10s |
| left | xp | False | 0.00 | 0.0238 | self_contact_stop |
| right | xp | False | 8.85 | 0.7468 | hold_lost |
| left | xm | False | 0.00 | 0.7849 | clearance_gate_not_reached |
| right | xm | True | 10.01 | 0.7549 | passed_10s |
| left | yp | False | 0.00 | 0.8052 | penetration_stop |
| right | yp | False | 0.08 | 0.8146 | penetration_stop |
| left | ym | False | 9.22 | 0.7879 | hold_lost |
| right | ym | True | 10.01 | 0.7423 | passed_10s |

完成 10 组，通过 4 组。长程阶段：not_started_short_gate_failed。

## 排查记录

xp 表示 x+0.5 mm/yaw+3°，xm 为相反；yp 表示 y+0.5 mm/yaw−3°，ym 为相反。完整轨迹、初态核验、终帧外部支撑和接触保护分类见同目录 audit.json、manifest.json、逐组 CSV/result.json。

曾根据右 xp 最长持握 8.85 s 和总时限错误猜测其被截断；随后核对停腕与终帧更正：4.35 s 停腕、24.07 s 结束，终帧当前持握为零且外部支撑约 0.362 N，是失去持握而非观察时间不足。原猜测不作为实验结论。

左 xp 在 0.07 s 因 link_3_0 与 link_1_0 的自接触约 2.34 N 停止，彼时尚未建立双指夹持，石子穿透仅约 0.024 mm；不能将此类失败都归因于摩擦。现有 IK 碰撞距离约束没有覆盖这一掌骨对，实际物理保护正常触发。下一步应先补全追踪路径的相关自碰撞约束，再考虑更长持握或后续任务，不能绕过保护。
