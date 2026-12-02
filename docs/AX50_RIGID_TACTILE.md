# AX50 RigidTactile 1.0.0

2026-12-02：已扩展至全部 22 个基础场景、左右手 44 组接口验收，见 [统一入口与完整清单](AX50_ALL_22_SCENES.md)。手模型版本与原参数不变。

目标：去掉 VBD 软掌、四面体指垫、桥接布料及双向软体反馈，保留 AX50 v3 骨长、关节、左右手、六轴腕和连续显示皮肤。

## 改动

- 外部碰撞使用由显示皮肤分区生成的 19 个刚体凸包；原硬芯碰撞面停用，避免两层重复接触。视觉皮肤仍按实际骨段姿态蒙皮，不模拟压陷、回弹。
- 原软层的三角面/四面体质量按实际密度计算，分配到最近支撑骨段，并更新质心与惯量。不是直接删掉质量，也不重复按外壳体积加质量。
- 掌面四对相邻分区是内部连续连接，排除这四对内部碰撞：拇指掌骨–食指掌骨、食指–中指、中指–环指、环指–小指。其余原有结构过滤保留，非相邻手指与外物碰撞继续启用。
- 触觉来自 Newton/MuJoCo 刚体求解器的真实接触力，单位 N，世界坐标系；按手部 body 汇总，只计外部接触。无软粒子、无 VBD，也不把显示网格变形当力信号。
- 每次 advance 提供瞬时、窗口平均和窗口峰值。平均值是逐物理步接触冲量除以时间，不是把噪声硬截为零。
- 默认步长 0.25 ms。1 ms 的显式关节 PD 测试出现腕部过冲，因此没有将其作为默认值。关节位置输入仍是弧度，腕部平移是米。
- 保留 AX50 VisualSkin v3 原 ZIP 与原研究目录；没有启动训练。

## 安装与统一入口

按 [便携场景安装](PORTABLE_NEWTON_SCENES.md) 执行 bootstrap。需要本仓库中的原 AX50 资产；没有实验机绝对路径依赖。

~~~bash
python scripts/bootstrap_scenes.py --install
python scripts/run_scene.py ax50-04 --side left
python scripts/run_scene.py ax50-04 --side right
python scripts/run_scene.py ax50-04 --side left --physics soft
python scripts/run_scene.py ax50-04 --side left --physics rigid --device cpu
~~~

统一入口中的 AX50 八场景默认改为 rigid；--physics soft 使用原软体入口。其他 22 个基础场景不变。场景物体沿用已有构建器，保留被动关节、叶片回复力、可断果梗；只替换手部求解方式。描线场景的笔毛仍有刚体关节，是物体，不是手部软体。

老研究控制器直接导入 ax50_visualskin 时仍使用旧软手；不要将旧的四区 soft_tactile 观测或 checkpoint 静默接到新观测。新环境显式导入 ax50_rigid，并按 body_names 建立观测映射。此版本没有声称旧策略训练结果可直接继承。

## 导入

~~~python
from ax50_rigid import HandRuntime
from ax50_rigid.scenes import create

hand = HandRuntime(side="right", wrist="six_axis", device="cuda:0")
# 或完整物体场景：
# hand = create("ax50-04", side="right", wrist="six_axis")

targets = hand.observe()["joint_position"].copy()
hand.set_targets(targets)
hand.advance(0.01)
touch = hand.tactile()
print(touch["body_names"])
print(touch["external_window_mean_force_on_body_N"])
print(hand.contact_records())
hand.reset()
~~~

动作数量：锁腕 21、六轴腕 27。关节名称及 canonical 左右手符号沿用原资产。触觉的 body 列表也包含没有碰撞面的腕支架，这些位置正常为零。压力（Pa）、真实传感器噪声和分辨率尚未建模。

CPU 触觉通过 mj_contactForce 读回并转换为与 GPU 相同的 shape0 受力符号；GPU 使用 Newton update_contacts。CPU 接触瞬时波动更明显，控制周期建议使用窗口平均值。

## 复测

~~~bash
python scripts/validate_scenes.py --group ax50
python scripts/validate_rigid_hand_suite.py
python scripts/render_rigid_hand.py
~~~

实测记录见 docs/evidence/rigid_tactile/。接触校准使用固定骨架、20 g 球和法向直线导轨，检查 0.1962 N、无接触、力方向和 reset；这是触觉校准，不是自由球抓取成功测试。关节逐个测正负小动作；场景短测也不替代完整操作任务验收。

性能数据是同机单手、无渲染、同样 0.1 秒模拟、预热后 3 次中位数；同时列出相同步长与默认步长。它不是 PPO 训练吞吐量，也不代表所有接触密集场景的加速比。
