# AX50 全部 22 场景接口验收

2026-12-02，44/44 通过。GPU Newton/MuJoCo，0.25 ms 子步。每组包含 0.5 s 启动、六轴腕逐轴正负运动、手指响应、动作映射、有限值/触觉、reset。独立进程顺序运行，不是批量向量化 reset 验收。

- summary.json：44 组运行结果。
- ax50-XX_left/right.json：实际资产、动作名、腕轴响应、reset 误差、场景 body 与 equality 数量。
- asset_preservation.json：22 个源资产的物体子树、网格和 equality 抽取一致性。
- mechanisms.json：静态树枝观测、实际手—物碰撞掩码、螺帽求解器耦合、扳机与夹具回弹及 reset。

完整任务控制器与任务成功率不属于这轮验收；无接触初态触觉为零，不代表逐场景真实接触正例已完成。
