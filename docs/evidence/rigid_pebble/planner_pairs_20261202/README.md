# 规划避碰补全后的扰动回归（2026-12-02）

使用已验证的 clearance_depth_v1 与 elliptic100；原手型、50 g 石子、mu=0.9、0.75 N 目标夹力、0.8 mm 穿透门槛不变。每手 5 组：原姿态，加 x=±0.5 mm 与 yaw=±3°，以及 y=±0.5 mm 与 yaw=∓3°。右手的 y 和 yaw 按镜像取反；全部实际初态都独立核验，不只记录请求参数。位置和朝向同时扰动，不能据结果分离两者各自影响。

每组一次独立启动，两个进程并行；这 10 个固定测试点不是随机总体成功率。进入下一阶段的预定门槛为 10/10 通过 10 s，然后自动运行左右手 30 s。

| 手 | 工况 | 通过 | 最长停腕持握(s) | 最大穿透(mm) | 分类 |
|---|---|---|---:|---:|---|
| left | nominal | True | 10.01 | 0.7807 | passed_10s |
| right | nominal | True | 10.01 | 0.7444 | passed_10s |
| left | xp | False | 9.62 | 0.8093 | penetration_stop |
| right | xp | False | 8.74 | 0.7435 | hold_lost |
| left | xm | False | 0.00 | 0.8453 | penetration_stop |
| right | xm | True | 10.01 | 0.7530 | passed_10s |
| left | yp | False | 0.00 | 0.7865 | clearance_gate_not_reached |
| right | yp | False | 0.08 | 0.8048 | penetration_stop |
| left | ym | False | 9.25 | 0.7897 | hold_lost |
| right | ym | True | 10.01 | 0.7431 | passed_10s |

完成 10 组，通过 4 组。长程阶段：not_started_short_gate_failed。

## 本次记录

本次采用自动生成的完整手内碰撞对和中间姿态检查；不修改物理碰撞过滤。详细改动和历史失败目标验证见 docs/AX50_PLANNER_COLLISION_PAIRS_20261202.md。分类根据终局和实际接触数据生成，不能把最长持握时间直接当成截止时仍在持握。
