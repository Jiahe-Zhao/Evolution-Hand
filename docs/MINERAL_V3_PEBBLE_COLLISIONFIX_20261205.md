# Mineral v3 刚体触觉手：抓石子碰撞修复复测（2026-12-05）

左右手均通过固定场景的完整物理流程：夹紧、抬升、停腕连续保持 10 秒、横向搬运 50 mm、放下、松手、撤离。仍为独立样机，不覆盖基准手，不加训。

## 实测结果

| 指标 | 左手 | 右手 |
|---|---:|---:|
| 连续停腕悬空保持 | 10.01 s | 10.01 s |
| 石子中心最大抬升 | 4.626 mm | 4.545 mm |
| 最终 X 搬运位移 | 49.641 mm | 50.599 mm |
| 目标中心误差 | 0.432 mm | 0.680 mm |
| 全物理子步最大穿透 | 0.7220 mm | 0.7227 mm |
| 拇指 / 食指峰值法向力 | 0.667 / 0.663 N | 0.644 / 0.664 N |
| 手内自碰撞力峰值 | 0 N | 0 N |
| 松手后指面撤离 | 25.000 mm | 25.000 mm |
| 总仿真时长 | 36.55 s | 32.95 s |

自碰撞未关闭，零自碰撞力是这组路径的测量结果。门槛仍为 0.8 mm；力矩上限拇指 0.2 Nm、食指 0.1 Nm，摩擦 0.9，石子 50 g。物理步长 0.00025 s，控制周期 0.01 s；Newton CPU MuJoCo、elliptic cone、impratio 100、40 次迭代。只验证此 CPU 路径，未声称 GPU 已通过。

## 修复内容

1. 所有形状（包括场景物体）的 shape_gap 统一为 0.0008 m，再重建求解器。原默认 0.1 m 与手皮 0.0008 m 混用。该参数不是皮肤厚度，也不是放宽穿透。
2. 禁用 MuJoCo MIDPHASE 加速筛选，绕过已复现的接触漏检。保留窄相碰撞、自碰撞和原过滤对；未定位到 BVH 内部具体代码行。
3. 把“停腕保持”单独计时；原脚本停腕后立即搬运，不能证明静止保持。滑移补紧同时用于保持与搬运阶段。补紧使用仿真物体状态，不是纯触觉策略。
4. 左手起抬门槛由每指 0.525 N 调到 0.60 N，持续 0.2 s 才抬；右手保留 0.525 N。没有增大驱动力矩、改手型或放宽穿透。未使用失败的镜像抓点或中央抓点候选。
5. 独立审计排除搬运帧，重新计算 10 秒停腕持握、实际网格最低点、目标 footprint、落地承重、松手撤离和末端 1 秒稳定性。视频摄像范围缓存复制顶点，避免共享缓冲覆盖。

原门槛左手停腕后只有约 0.20 s 连续保持；右手先能保持 10 秒，但搬运掉落。启用保持阶段补紧后右手通过；左手提高起抬门槛后通过。强制改为停腕指面朝向的对照更差，已回退。失败记录摘要见 [trial_history.json](evidence/mineral_pebble_collisionfix_20261205/trial_history.json)。这些是固定初始条件下的脚本控制验收，不是多种子成功率或 PPO 成绩。

## 从仓库复现

先按仓库 portable_runtime 安装说明准备环境，用该环境的 `python` 执行。路径均相对仓库，无远端绝对路径依赖；原基准资产不变。

```bash
python scripts/hand_vnext/run_mineral_v3_grasp.py --side left --run-label accepted --grip-gate 0.60
python scripts/hand_vnext/run_mineral_v3_grasp.py --side right --run-label accepted --grip-gate 0.525
python scripts/hand_vnext/audit_pebble_collisionfix.py --side all --run-label accepted
python scripts/hand_vnext/render_mineral_v3_grasp.py --side both --run-label accepted
```

抓点默认读取运行目录中的 plan；不存在时读取已提交的 `configs/hand_vnext/pebble/plan_left.json` 和 `plan_right.json`。动作按名映射，保留四指侧摆与 PIP/DIP 自然联动。运行结果位于 `outputs/hand_vnext_20261205/mineral_v3_grasp/`。

无需重跑物理也能审计和重新渲染：

```bash
mkdir -p outputs/hand_vnext_20261205/mineral_v3_grasp
unzip -o docs/evidence/mineral_pebble_collisionfix_20261205/accepted_raw.zip -d outputs/hand_vnext_20261205/mineral_v3_grasp
python scripts/hand_vnext/audit_pebble_collisionfix.py --side all --run-label accepted
python scripts/hand_vnext/render_mineral_v3_grasp.py --side both --run-label accepted
```

## 交付

- [左手正常速度视频](evidence/mineral_pebble_collisionfix_20261205/left.mp4)
- [右手正常速度视频](evidence/mineral_pebble_collisionfix_20261205/right.mp4)
- [接触力、承重、穿透、位移与撤离曲线](evidence/mineral_pebble_collisionfix_20261205/force_curves.png)
- [左手独立审计](evidence/mineral_pebble_collisionfix_20261205/left_audit.json)、[右手独立审计](evidence/mineral_pebble_collisionfix_20261205/right_audit.json)
- [原始 NPZ、CSV、实际接触记录与模型元数据](evidence/mineral_pebble_collisionfix_20261205/accepted_raw.zip)

视频 30 fps，按物理时间取帧，不慢放；结尾最多一个显示帧的补齐。红色为拇指、蓝色为食指接触力标记。

验证：独立左右手审计均通过；停腕保持期间六轴腕目标逐轴极差均为零；9 项手型比例/碰撞策略回归测试通过；原始记录压缩包完整性检查通过。
