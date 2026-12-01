# AX50 RigidTactile：50 g 抓石子移植试验（2026-11-30）

状态：入口接通，左右手物理试跑完成，抓取未通过。没有训练或修改手型。

## 复现
在项目已安装依赖和解包 AX50 资产后：
```bash
python scripts/rigid_pebble/run.py --mode replay
python scripts/rigid_pebble/run.py --mode retarget --side left
python scripts/rigid_pebble/run.py --mode retarget --side right
python scripts/rigid_pebble/render.py
```
输出在 outputs/rigid_pebble_1130。默认使用 CUDA。场景模型和初始化记录全部来自仓库相对路径。原软体结果 JSON 仅用于历史对照，其历史绝对路径不参与执行。

## 条件与结果
50 g 石子，摩擦系数 0.9；拇指/食指力矩上限分别 0.2/0.1 Nm。
刚体加接触触觉，软体粒子数为零，不绑定石子，不撤去托盘来伪造离地。
左手初始骨架位置映射误差为零，右手镜像最大误差 0.000116 mm。

| 试验 | 物理时间 | 最高相对抬升 | 无支撑持握 |
| --- | --- | --- | --- |
| 左手原记录关节运动移植 | 2.5 s | 0.0029 mm | 0 s |
| 左手调整闭合位置 | 4.2 s | -0.0033 mm | 0 s |
| 右手调整闭合位置 | 4.2 s | -0.0033 mm | 0 s |

原记录是实际关节运动，不是原控制器目标，因此不能称为原控制器等效复现。
左手原运动试验拇指/食指峰值接触力为 0.273/0.133 N，随后丢失接触。
调整闭合位置的两次试验中，两指实际接触力全程为零；末尾托盘承担约 0.49 N。
几何优化达到目标间隙不代表实际动力学已到达相同姿态。当前尚未定位是关节跟踪、其他部位约束还是 CPU/GPU 接触几何差异造成；不要归因于手型或触觉故障。
两次调整试验目标石最大接触重叠约 0.076/0.078 mm（含托盘接触），不能解释为皮肉形变。
此前软体直提对照同样没有完成无支撑持握。

验收定义：抬升至少 2 mm，所有非手支撑法向力低于 0.02 N，拇指与食指接触各大于 0.02 N，持续至少 1 s。本次均未满足。

视频取实际记录帧，每秒抽取30帧，以15fps播放；显示网格不是软体物理。接触点来自物理接触记录，未接触时不画指端接触点。
下一步：对照实际关节与目标误差，检查指端真实间隙，再决定控制适配。无需追加训练。


## 排查与局部修正（2026-11-30）

结论：两指接触力为零的直接原因是未到达石子；拇指近节的刚体外壳 `link_1_1` 与食指掌骨 `link_2_0` 发生自碰撞，使原目标姿态不可达。原搜索只优化两处指端—石子距离，遗漏了这处手内干涉与托盘间隙。不是左右手符号映射或触觉计分错误。

### 证据
- 1.2 s 时，左手拇指/食指与石子间隙为 0.725/1.449 mm，右手为 0.725/1.217 mm。
- 原目标姿态在上述手内碰撞对的重叠量为左 2.579 mm、右 2.596 mm。
- 在末尾状态继续实际 GPU 物理回放 0.2 s，该对接触力为左 6.477 N、右 6.754 N；拇指关节控制力矩已达到原 0.2 Nm 上限，并由约束力矩抵消。
- CPU 正运动学与 GPU 记录的位置差均低于 0.1 微米。逐步运行与 CUDA graph 的关节结果一致；未发现映射、控制输入遗漏或 graph 缓存问题。
- 早期还有拇指末节碰托盘，不能把零目标接触力解释为“完全没有任何接触”。
- CPU 重建的接触列表不能替代 GPU 实际约束力诊断；诊断脚本使用 CPU 算距离，使用实际 GPU 回放读接触力。

### 修正与复测
新增 `--mode constrained`，在原九个拇指/食指关节的有界搜索中，为已定位的手内碰撞对和各刚体皮肤—托盘加入 0.5 mm 间隙约束。不改手型、骨长、摩擦、质量或力矩上限，不关闭自碰撞，不训练。
搜索器达到迭代预算，未满足其数学收敛标志；但两端姿态满足独立几何检查：目标间隙误差低于 0.05 mm、约束间隙至少 0.45 mm。几何可行性和优化器收敛分别记录，不混为通过。

左右手各复测 4.2 s：
- 1.2 s 时最大手指角度误差均约 0.076°，原拇指误差约 2.4°/2.6°。
- 每 10 ms 记录的自碰撞力均为零；这是采样记录，不是全子步无接触证明。
- 左手拇指/食指峰值法向力为 0.092/0.052 N，右手为 0.089/0.061 N；两指接触已恢复，但并非持续稳定。
- 手对石子的最大向上力为左 0.060 N、右 0.069 N，仍低于重量 0.491 N。
- 两侧数值有限，无支撑持握均为 0 s；抓取仍未通过。

当前修复范围是这组姿态搜索的局部碰撞约束，并非通用全场景无碰撞规划器。下一步应增加实际接触力反馈与抬升门槛，再评估能否稳定持握，不能把本次修复说成抓取成功。

### 复现补充
```bash
python scripts/rigid_pebble/diagnose.py --side left
python scripts/rigid_pebble/diagnose.py --side right
python scripts/rigid_pebble/run.py --mode constrained --side left
python scripts/rigid_pebble/run.py --mode constrained --side right
python scripts/rigid_pebble/summarize_diagnosis.py
python scripts/rigid_pebble/render.py --mode constrained
```
`docs/evidence/rigid_pebble/` 保存原始诊断、修复后结果与曲线数据；视频由对应物理记录渲染。


## 先夹紧、再抬手（2026-12-01）

新增 `--mode force_tracking`，保持原模型、50 g 石子、摩擦和拇指/食指 0.2/0.1 Nm 力矩上限。

- 接触力目标为每指 0.5 N。两指实际窗口法向力和滤波值都至少 0.35 N，连续 0.2 s，才允许抬手。
- 0.35 N 是本次 50 g、摩擦系数 0.9 的预夹持门槛：理想对向摩擦预算约 0.63 N，大于重量 0.491 N；不是已实现持握的证明，仍以离地和支撑力验收。
- 抬手指令用 2 s 平滑增加至 2.5 mm；若任一指滤波力低于 0.25 N，暂停升高并重新夹紧。
- 每 50 ms 依据模拟器中石子的实际位姿更新闭合目标，接触力按 10 ms 窗口反馈。这是使用真实物理状态的控制验证，不是仅靠触觉估计位姿的部署控制器。
- 保留原掌骨间隙检查，并新增两指末端间隙约束。中间试验发现两指会互顶，该中间结果保存在远端 `outputs/rigid_pebble_1130/pre_tip_guard/`，不计为夹紧成功。
- 本次控制调整不修改手型、不关闭碰撞、不训练、不绑定石子。

复现：
```bash
python scripts/rigid_pebble/run.py --mode force_tracking --side left
python scripts/rigid_pebble/run.py --mode force_tracking --side right
python scripts/rigid_pebble/summarize_grip.py
python scripts/rigid_pebble/render.py --mode force_tracking
```

最终结果以 `docs/evidence/rigid_pebble/force_gated_summary.json` 和对应 CSV 为准。`summarize_grip.py` 会检查是否出现未满足门槛便发出抬手指令的情况。


最终左右手各运行 8 s，状态全部有限，抬手门槛检查通过，抬手指令全程为 0 mm。
左手拇指/食指峰值为 0.217/0.111 N，右手为 0.205/0.132 N，均未达到每指 0.35 N 的门槛。
石子最大横移分别为 5.36/5.06 mm；无支撑持握均为 0 s。
每 10 ms 采样的最大自碰撞力为零，目标石最大接触重叠约 0.251/0.239 mm。
因此“先夹后抬”的控制顺序已经实现，但夹紧阶段仍失败，不能标为抓取成功。后续需要改善接触位置与相向挤压关系，而不能降低抬手门槛来制造成功。


## 两侧相向夹紧复测（2026-12-01）

保持 AX50 RigidTactile 手型、50 g 石子、摩擦系数 0.9、力矩上限和自碰撞。新增 antipodal_plan.py 和 run_antipodal.py：选石子两侧的固定表面区域，以指腹掌侧区域接近；两指分别向 0.5 N 调节，强侧暂停加压等待弱侧，减少单侧推走石子。最终使用 front_edge 方案，初始姿态保存在 assets/rigid_pebble_1130/antipodal_front_edge_{left,right}.json，无需依赖远端 outputs 或绝对路径。

保留每指实际和滤波法向力均达到 0.35 N、连续 0.2 s 才抬手的门槛；低于 0.25 N 暂停升高并重新夹紧。门槛触发后固定夹持参考并向上移动，避免 IK 跟随留在托盘上的石子而抵消抬手。测试请求 10 mm / 1 s，受力不足时实际指令会暂停。

| 指标 | 左手 | 右手 |
|---|---:|---:|
| 夹稳门槛触发时刻 | 2.13 s | 1.87 s |
| 抬手前最大横移 | 0.228 mm | 0.257 mm |
| 双指均超过门槛时水平力夹角余弦中位数 | -0.99955 | -0.99943 |
| 全程最大横移 | 0.233 mm | 1.477 mm |
| 拇指/食指峰值法向力 | 0.657/0.656 N | 0.891/0.838 N |
| 石子最大升高 | 0.034 mm | 0.354 mm |
| 无支撑持握 | 0 s | 0 s |
| 10 ms 采样最大自碰撞力 | 0 N | 0 N |
| 最大目标接触重叠 | 0.570 mm | 0.677 mm |

**结果：夹紧显著改善，抓起未通过。** 两手均无提前抬手指令。水平力相向不等于能向上托住：抬升过程中接触区域向末端/侧缘迁移，法向力下降，手对石子的向上合力随后转负，托盘仍承担载荷。右手末段食指接触也不再稳定处于掌侧，因此不能声称全程指腹中央夹持。下一步应改进抬升过程的接触保持和受力方向，不能降低门槛或增加摩擦来代替成功。

本轮从重新规划的预抓姿态初始化，尚未验证从任意初始位置到此姿态的到达路径。碰撞规划约束覆盖关键掌骨/指节、两指和托盘，不能当作任意动作的全局无碰撞保证。法向力为 10 ms 窗口反馈，接触点/方向为采样时刻实际物理接触。

更水平的指节方案和额外重力补偿试验未改善结果，已留在 outputs 的诊断归档，不进入最终控制器。最终 gravity_compensation=false，未修改手资产、未训练。GPU 实际接触摩擦已核验为 0.9；CPU 原生模型中旧摩擦值并不代表 GPU 更新失败。

复现（项目环境）：
```bash
python scripts/rigid_pebble/run_antipodal.py --side left
python scripts/rigid_pebble/run_antipodal.py --side right
python scripts/rigid_pebble/render_antipodal.py --lift-mm 10
```
证据：docs/evidence/rigid_pebble/antipodal_summary.json、左右手 antipodal_10mm CSV 和 result.json。视频由同次记录渲染，全手与局部同步，红色为拇指、青色为食指，箭头表示手施加给石子的实际接触力；视频为 2 倍慢放。曲线区分指令升高与石子实际升高，并标注各自门槛时刻，失败末段保留。


### 摩擦敏感性诊断（2026-12-01）

新增可选 --hand-friction，默认仍为 0.9；只改变手部材料摩擦，石子和托盘保持 0.9，不改变手型、控制器和门槛。1.5、3.0 是诊断参数，不是建议的真实材料值。输出带独立 mu 后缀，不覆盖原结果。

左右手在 1.5 下分别于 1.87/1.69 s 达到 0.8 mm 接触重叠停止阈值，均未触发抬手门槛；3.0 下分别于 1.45/1.42 s 停止，同样未抬手。3.0 的 GPU 手石实际接触摩擦已核验为 3.0。四组无支撑持握均为零。

原始 0.9 记录的力向量分解显示：左手 2.4 s 两接触切向/法向比约 0.171/0.115，2.6 s 为 0.211/0.252；右手 2.4 s 为 0.250/0.081，并非典型的切向力持续达到摩擦极限。3 s 后接触法向的竖直分量转为向下。

结论：现有证据不支持单纯摩擦系数不足；接触迁移与向上力不足更直接。增摩擦时法向承载反而明显下降、重叠增大，提示还需排查接触求解参数/收敛和力读取一致性，不能据此断言真实高摩擦材料会更差。这些对照在抬手前停止，不能单独排除抬手阶段摩擦的影响。保持默认 0.9，未采用高摩擦作为修复。


### 更大正压力对照（2026-12-01）

保持手型、摩擦 0.9、力矩上限 0.2/0.1 Nm、控制路径、最大目标压入量 2 mm 和 0.8 mm 接触重叠停止条件。每指目标从 0.5 N 提至 0.75、1.0 N；抬手门槛对应提高为 0.525、0.7 N，仍需实际与滤波力连续满足 0.2 s。没有降低门槛，默认目标仍为 0.5 N。低力暂停阈值仍为 0.25 N。

| 每指目标 | 左手最大升高 | 右手最大升高 | 无支撑持握 |
|---|---:|---:|---:|
| 0.5 N（原结果） | 0.034 mm | 0.354 mm | 0 s |
| 0.75 N | 0.109 mm | 1.592 mm | 0 s |
| 1.0 N | 0.529 mm | 0.979 mm，接触重叠停止 | 0 s |

抬手前两指较小法向力的最大值：左手 0.396→0.577→0.744 N，右手 0.411→0.592→0.758 N，说明实际预夹力确实增加，不能把目标值当成实测值。0.75 N 右手峰值拇指/食指约 1.154/1.106 N，但随后接触丢失。1.0 N 右手在 2.86 s、重叠 0.802 mm 时停止；该组是截断试验，不能据最大升高低于上一档断言更大夹力一定更差。所有组 10 ms 采样自碰撞峰值为零。

结论：更大预夹力有所帮助，但不能单独解决；抬升中的接触迁移和正压力下降仍存在。最终左手两指压入目标达到 2 mm 上限，实际力却下降，不能仅继续加目标力来维持夹持。先保留默认参数，不修改手型。下一步应查抬升时接触保持及接触求解，避免以更大重叠替代真实承载。

复现：run_antipodal.py --side left/right --grip-target 0.75（或 1）；完成两档后运行 summarize_grip_sweep.py。证据位于 docs/evidence/rigid_pebble/grip_target_sweep.json 及各组 CSV/result.json。曲线输出 outputs/rigid_pebble_1130/grip_target_sweep.png，虚线标各自抬手门槛触发时刻。本轮每组一次确定性对照，未做多种子泛化验证。


### 夹紧后慢速抬升与 8 秒观察（2026-12-01）

实际重跑左右手，非复用上一轮视频。手型、摩擦 0.9、力矩上限和碰撞设置不变。每指目标 0.75 N，实际及滤波力达到 0.525 N 连续 0.2 s 才启动抬升；请求 10 mm / 3 s，任一指滤波力低于 0.525 N 暂停升高并继续夹紧。门槛触发后观察 8 s，不将暂停期间计作成功持握。

| 指标 | 左手 | 右手 |
|---|---:|---:|
| 仿真时长 | 10.56 s | 10.15 s |
| 夹稳门槛触发 | 2.55 s | 2.14 s |
| 最大指令升高 | 7.363 mm | 8.087 mm |
| 石子实际最大升高 | 0.014 mm | 0.157 mm |
| 外部支撑法向力最低值 | 0.160 N | 0.087 N |
| 合格无支撑持握 | 0 s | 0 s |
| 仅要求双指接触且外部支撑低于 0.02 N 的最长时间 | 0 s | 0 s |
| 最大接触重叠 | 0.667 mm | 0.742 mm |
| 最终手对石子向上合力 | -0.554 N | -0.808 N |

两手没有提前抬手、没有采样到额外自碰撞，均正常跑完观察窗口。但石子始终由托盘承重，没有稳定离开托盘；后半段夹持力仍存在，竖直合力却向下。慢速抬升和提高维持力门槛没有解决接触迁移，不能把石子留在托盘上误报为留在手里。此方案结果比此前右手 0.75 N、1 s 抬升的瞬时 1.59 mm 升高更差，因此不作为已验证成功控制器。

复现：
```bash
python scripts/rigid_pebble/run_antipodal.py --side left --grip-target .75 --lift-seconds 3 --post-gate-seconds 8 --maintain-force .525 --run-label slow_hold
python scripts/rigid_pebble/run_antipodal.py --side right --grip-target .75 --lift-seconds 3 --post-gate-seconds 8 --maintain-force .525 --run-label slow_hold
python scripts/rigid_pebble/summarize_slow_hold.py
python scripts/rigid_pebble/render_antipodal.py --grip-target .75 --run-label slow_hold
```

证据为 slow_hold_summary.json 及对应 CSV/result.json。视频保留完整失败过程，整手与局部同步，实际接触点和力箭头、时间、夹持力、向上力及合格持握计时叠加，2 倍慢放。默认控制参数保持不变。


### 为什么看起来很滑：同轨迹求解器诊断（2026-12-01）

核验实际默认配置：SolverMuJoCo/MJWarp，pyramidal 摩擦锥、impratio=1、40 次最大迭代、GPU tolerance=1e-6；CPU 模型 tolerance 约 1e-8，不能误用 CPU 值描述 GPU。皮肤 geom_solref=[0.02,0.353553]，solimp=[0.9,0.95,0.001,0.5,2]，condim=3。mu=0.9 已在实际接触中核验。

底层 Newton 转换函数明确将 MuJoCo 对 geom2 的力取负，存为 shape0 受力，任务再按石子属于 shape0/1 换算；未发现这条符号约定错误。以 10 ms 记录的刚体姿态差分计算接触处相对切向速度（有接触力 >0.1 N，t=2.6~3.8 s），左右手中位数约 3.22/4.25 mm/s，95 分位约 4.68/5.16 mm/s，说明是真实相对滑移，而非纯视觉错觉。该速度为姿态差分估计，非逐物理子步读数。

左手固定重放上一轮所有关节目标，不重新运行反馈 IK，以隔离求解器影响。手型、摩擦、力矩上限、目标序列保持一致：

| 求解方式 | 最大升高 | 最长满足原离地/双指接触判据时间 |
|---|---:|---:|
| pyramidal / impratio 1（基线重放） | 0.014 mm | 0 s |
| elliptic / impratio 1 | 0.062 mm | 0 s |
| elliptic / impratio 10 | 4.238 mm | 2.71 s |

**这是诊断敏感性证据，不是正式验收通过。** 诊断脚本有意重放完整目标序列，不执行原控制器的 0.8 mm 重叠停止条件；elliptic10 全接触最大重叠达到 0.828 mm。末帧外部支撑又回到 0.485 N，不能报告为全程悬空持握。原基准手和正式运行默认求解器未更改。后续需在原穿透/自碰撞门槛下重新跑左右手闭环验证。

当前证据支持：接触软约束导致的数值滑移是重要因素，并非单纯材料摩擦不足；滑移后接触滚到上缘，受力转向下，进一步失去承载。MuJoCo Warp 的 pyramidal 接触正则项显式包含 mu 的平方项，法向与切向约束耦合，能解释此前增大 mu 同时改变穿透/法向承载的敏感性；它并不是只把真实材料变粗糙。不能把此前高 mu 的失败直接解释为人手高摩擦也更差。

官方参考：
- https://mujoco.readthedocs.io/en/latest/modeling.html （Preventing slip / solver parameters）
- https://mujoco.readthedocs.io/en/3.7.0/overview.html （soft-constraint slip）

复现：python scripts/rigid_pebble/audit_slip_solver.py --side left --profile base（或 elliptic、elliptic10）。依赖上一轮 slow_hold NPZ；先按上一节生成。原始记录为 docs/evidence/rigid_pebble/solver_audit_left_*.json/csv。


### 抓点下移 2 mm、水平压紧后抬升（2026-12-01）

本轮实际重跑左右手。保持手型、50 g 石子、mu=0.9、力矩上限和自碰撞。抓点位于石子包围盒中心高度下方 2 mm 的两侧表面；规划压紧方向为相反水平向量，控制过程中重新投影到世界水平面。使用独立冻结计划 antipodal_lower2_left/right.json，不覆盖 front_edge 计划或基准手。几何预抓误差左/右 0.599/0.306 mm，最小掌侧方向对齐余弦 0.953/0.960，关键碰撞间隙 0.404/0.334 mm；这些是初始几何指标，不等于运行中实际接触始终位于该点。

采用 elliptic 摩擦锥、impratio=10 的诊断候选设置，每指目标 0.75 N，实际和滤波力达到 0.525 N 连续 0.2 s 才抬手；请求 10 mm/3 s，滤波力低于 0.525 N 暂停抬升。右手原 2 mm 目标压入行程不足以夹稳，因此本轮两手将控制目标的允许闭合行程设为 4 mm。**这是虚拟位置目标行程，不是允许碰撞穿透 4 mm；真实接触穿透停止值仍为 0.8 mm**，自碰撞力停止值仍为 1 N。

| 指标 | 左手 | 右手 |
|---|---:|---:|
| 夹稳后启动抬升 | 3.91 s | 4.47 s |
| 运行终止时间 | 6.11 s | 8.65 s |
| 石子最大升高 | 0.161 mm | 1.371 mm |
| 最大横移 | 0.886 mm | 2.861 mm |
| 外部支撑法向力最低值 | 0.364 N | 0.0225 N |
| 合格无支撑持握 | 0 s | 0 s |
| 最大目标接触重叠 | 0.8048 mm | 0.8005 mm |
| 停止原因 | contact_limit | contact_limit |

两手均未提前抬手，10 ms 采样最大自碰撞力为零；第一次采样发现穿透超过 0.8 mm 即停止。预定夹稳后 8 s 观察被此条件提前截断，不能报告为完成 8 s 持握。右手接近卸掉托盘载荷，但最低支撑仍高于 0.02 N 且最大升高不到 2 mm；左手后段又出现向下压。**本轮未通过，保留原穿透门槛，不将近乎离地报成成功。** 同时改了接触点和候选求解方式，本轮不是两因素的独立消融。

复现最终运行：
```bash
python scripts/rigid_pebble/run_antipodal.py --side left --plan-name lower2 --solver-profile elliptic10 --grip-target .75 --lift-seconds 3 --post-gate-seconds 8 --maintain-force .525 --max-indent-mm 4 --run-label lower2_press
python scripts/rigid_pebble/run_antipodal.py --side right --plan-name lower2 --solver-profile elliptic10 --grip-target .75 --lift-seconds 3 --post-gate-seconds 8 --maintain-force .525 --max-indent-mm 4 --run-label lower2_press
python scripts/rigid_pebble/summarize_slow_hold.py --run-label lower2_press
python scripts/rigid_pebble/render_antipodal.py --grip-target .75 --run-label lower2_press
```

plan_lower_contacts.py 是再规划入口；实际运行优先用已提交的冻结 JSON，优化器参数版本变化不保证再次搜索得到完全同一姿态。各计划包含生成时的位置权重和掌侧角度搜索界限。证据为 lower2_press_summary.json 及对应 CSV/result.json。视频是本轮真实刚体记录，含整手/局部同步、实际接触点/接触力，2 倍慢放，保留停止前全部过程。


### 围绕实际质心调整抓点（2026-12-01）

读取惯性定义的石子实际质心，而非仅使用外形中心。左手场景 COM-bbox 中心差为 [0.041,-0.011,0.075] mm，上一轮抓点高度约在 COM 下方 2.075 mm。分别规划水平夹持连线穿过 COM（com0）与 COM 下方 0.75 mm（com_low075），每档保留角度 115/105/125 度的小范围几何搜索，冻结左右手计划。只改变抓点与相应预抓姿态，手型、质量、mu=0.9、elliptic/impratio10、力矩上限、0.75 N 目标、0.525 N/0.2 s 启动门槛、0.525 N 低力暂停、4 mm 虚拟闭合目标行程、10 mm/3 s 请求、8 s 后续观察均沿用上一轮。实际接触穿透仍以 0.8 mm 为停止门槛，自碰撞停止门槛仍为 1 N。

| 方案 | 左手最长无支撑持握 | 右手最长无支撑持握 | 状态 |
|---|---:|---:|---|
| 原 COM 下方约 2.075 mm | 0 s | 0 s | 穿透停止 |
| 穿过 COM | 3.46 s | 2.45 s | 短时持握达标，末段重新受到外部支撑 |
| COM 下方 0.75 mm | 0 s | 2.02 s | 左手初始化自碰撞停止，淘汰 |

com0 左/右最大升高为 5.685/5.589 mm，最大目标接触重叠为 0.7868/0.7624 mm，采样自碰撞峰值均 0 N，数值有限。连续合格持握区间分别为约 [4.58,8.04] s 与 [3.90,6.35] s。合格条件仍为升高至少 2 mm、外部支撑法向力低于 0.02 N、双指法向力各大于 0.02 N。两组均正常跑满夹稳后 8 s，但末帧外部支撑恢复到 0.578/0.647 N，不能称为全程持握成功。既有 passed 字段表示最长合格时间至少 1 s，而非最终仍在手中，视频标题明确显示 best hold 与 end supported。

新增实际接触力相对于 COM 的力矩记录（瞬时采样，N·m）：com0 合格区间均值左/右约 0.000124/0.000208，峰值 0.000714/0.000671。它用于观察转动趋势，不能仅凭力矩小推断已稳定。初始水平抓点连线穿过 COM 的几何设计不保证实际接触点始终在该连线上。

com_low075 左手在第一帧出现 12.18 N 自碰撞并立即停止，目标石穿透仅 0.0147 mm；这不是石子穿透导致的停止。现有几何规划仅检查若干关键间隙，尚不等同于全手所有配对碰撞检查。失败候选和证据保留，不作为可用姿态。最终选用 com0。

复现小范围搜索与四组物理测试：
```bash
python scripts/rigid_pebble/sweep_com_contacts.py --side left
python scripts/rigid_pebble/sweep_com_contacts.py --side right
```
复现已冻结的优选姿态：
```bash
python scripts/rigid_pebble/run_antipodal.py --side left --plan-name com0 --solver-profile elliptic10 --grip-target .75 --lift-seconds 3 --post-gate-seconds 8 --maintain-force .525 --max-indent-mm 4 --run-label com0
python scripts/rigid_pebble/run_antipodal.py --side right --plan-name com0 --solver-profile elliptic10 --grip-target .75 --lift-seconds 3 --post-gate-seconds 8 --maintain-force .525 --max-indent-mm 4 --run-label com0
python scripts/rigid_pebble/summarize_slow_hold.py --run-label com0
python scripts/rigid_pebble/render_antipodal.py --grip-target .75 --run-label com0
```

视频使用同一物理记录，绿点 COM 表示实际质心的投影位置，红/青点和箭头为实际拇指/食指接触与施加给石子的力，2 倍慢放。完整保留末段重新接触支撑的过程。证据：com0_summary.json、com_low075_summary.json、com0_hold_intervals.json 及四组 CSV/result.json。每组一次试验，尚未多次重复验证，未替换基准手或默认控制配置。


### 抬起后停腕、持续夹紧与 10 秒验收（2026-12-01）

沿用 com0 冻结抓点、原手型、质量、mu=0.9、elliptic/impratio10、力矩上限和 0.8 mm 穿透停止门槛。新增 --stationary-hold：双指夹稳后抬升，升高至少 3 mm 且已无支撑至少 0.1 s 时，固定六轴腕目标；停腕后的连续合格持握另计，必须达到 10 s，不能把抬升阶段或重新接触托盘时间算入。

停腕后维持实际夹紧水平，每指目标下限取当时滤波法向力与 0.75 N 较大值，上限 0.85 N。根据模拟器实测石子高度，下降超过 0.05 mm 且滤波下滑速度超过 0.05 mm/s 时，每 50 ms 附加 0.01 mm 水平闭合目标，累计不超过 0.4 mm。穿透达到 0.74 mm 不再增加闭合量，原 0.8 mm 停止条件保持不变。这是使用仿真真值的控制验证，尚非仅靠触觉部署的滑移估计器。

首轮直接将目标切换到石子当前位姿，造成目标跳变与向下跟随，已弃用。修正版在停腕瞬间保留原关节目标对应的指腹位置，冻结世界空间抓点参考，仅叠加水平力控和滑移补紧，避免切换时重新瞄准。初轮文件与错误版本的右手重放留在 outputs/rigid_pebble_1130/hold_switch_diagnostics 等诊断记录，不混入最终 com_hold10_v2。最终左右手均使用修正后的 contact_policy，报告已核验一致。

| 指标 | 左手 | 右手 |
|---|---:|---:|
| 停腕时刻 | 4.97 s | 4.01 s |
| 停腕后最长连续合格无支撑持握 | 1.03 s | 0.10 s |
| 包含抬升阶段的最长合格无支撑持握 | 1.46 s | 0.21 s |
| 最大石子升高 | 3.035 mm | 3.679 mm |
| 最大实际穿透 | 0.7987 mm | 0.7665 mm |
| 累计额外补紧目标 | 0.23 mm | 0.40 mm |
| 实际仿真总时长 | 21.24 s | 20.26 s |
| 10 秒验收 | 未通过 | 未通过 |

两手均正常跑满夹稳后 18 s 的观察窗口，未触发穿透或自碰撞停止，数值有限，采样自碰撞峰值 0 N。停腕后六轴目标各自的峰峰变化均为零；实际腕根受 PD 柔顺性影响，最大平移变化左/右 0.390/0.155 mm、角度变化 0.508/0.131 度，未将手腕改成物理固定约束。末帧外部支撑力约 1.171/0.446 N，因此不能报告为稳定留在手中。单纯停腕并补紧未改善这组姿态的长时持握，实际向上承载力在停腕后下降；仍需排查接触滑移与法向方向变化，而不是继续无上限加压。原 com0 移动抬升结果保留，未替换为成功版本。

复现最终修正版：
```bash
python scripts/rigid_pebble/run_antipodal.py --side left --plan-name com0 --solver-profile elliptic10 --grip-target .75 --lift-seconds 3 --post-gate-seconds 18 --maintain-force .525 --max-indent-mm 4 --stationary-hold --run-label com_hold10_v2
python scripts/rigid_pebble/run_antipodal.py --side right --plan-name com0 --solver-profile elliptic10 --grip-target .75 --lift-seconds 3 --post-gate-seconds 18 --maintain-force .525 --max-indent-mm 4 --stationary-hold --run-label com_hold10_v2
python scripts/rigid_pebble/summarize_slow_hold.py --run-label com_hold10_v2
python scripts/rigid_pebble/render_antipodal.py --grip-target .75 --run-label com_hold10_v2
```

证据：com_hold10_v2_summary.json、com_hold10_v2_wrist_audit.json、左右手 CSV/result.json。视频计时为停腕后的连续持握，曲线新增连续持握时长，虚线标停腕时刻，点线标夹稳启动时刻，2 倍慢放。没有承诺连续 10 秒成功，每组一次复测。

补充计时：若去掉升高至少 2 mm 的高度条件，仅要求停腕后双指接触且外部支撑低于 0.02 N，左右手最长分别为 1.28 / 0.1 s，仍均未达到 10 s。正式合格持握表沿用原 2 mm 高度判据。

### 固定夹爪接触求解对照（2026-12-01）

未改手型、控制器或默认求解参数。使用原场景实际 50 g 石子网格与惯量（冻结于 assets/rigid_pebble_1130/fixture_stone.npz），mu=0.9；静态平夹爪，无地面或托盘。先在无重力、禁止旋转条件下将每侧法向预载校准到约 0.75 N，再固定夹缝释放。base 与 elliptic 采用匹配预载，夹缝不同；elliptic10/100 的夹缝和预载完全相同。自由石子释放后不保证维持预载。

| 接触设置 | 限制转动、仅竖向自由滑动 | 完全自由石子 |
|---|---|---|
| pyramidal / impratio1 | 6.46 s 下滑 20.03 mm，触发停止 | 0.08 s 下滑超过 20 mm |
| elliptic / impratio10（当前手设置） | 10 s 下滑 1.7040 mm | 0.15 s 下滑超过 20 mm |
| elliptic / impratio100（候选） | 10 s 下滑 0.17043 mm | 0.16 s 下滑超过 20 mm |

引导条件不提供竖向驱动、摩擦或支撑：撤掉夹爪后 0.1 s 下落 49.17258 mm，与离散重力积分预期 49.172625 mm 一致。它限制转动，因此不能当作自由抓持成功。引导测试末段夹力约 0.752 N/侧，向上力约 0.4905 N，但仍有近匀速滑移。相同夹缝下提高 impratio 将滑移减到约十分之一，说明接触软约束的数值滑移是重要因素。将 elliptic10 时间步从 0.25 ms 减半、迭代从 40 提到 160 后，下滑仍为 1.70335 mm，与原值仅差 0.00066 mm；这组联合加精度没有明显改善。

完全自由石子会旋转约 8–10 度，夹力衰减至失去接触，三组均失败。不能据引导测试宣称整手已能稳定持握，也不能单纯归因于石子摩擦系数太小。所有对照最大接触穿透低于 0.102 mm，保留 0.8 mm 门槛。每组一次诊断试验；尚未把候选参数用于左右整手验证。

复现：`python scripts/rigid_pebble/run_fixture_comparison.py`，整理：`python scripts/rigid_pebble/summarize_fixture_control.py`。原始 CSV、JSON 和曲线位于 [fixture_control](evidence/rigid_pebble/fixture_control/)。下一步应以相同整手轨迹对比 elliptic10/100，同时记录旋转、法向力衰减和实际穿透，不先改变手型或提高夹紧上限。

### 左右整手接触参数对照（2026-12-01）

加入可选 elliptic100，不改变默认设置。四组重新运行，同一 com0 抓点、原手型、50 g 石子、mu=0.9、0.75 N 夹力目标、原力矩上限、夹稳后抬升、停腕及下滑补紧规则。闭环反馈会改变实际动作时序，因此这是相同控制规则的参数对照，不是逐帧完全相同的开环动作重放。仍以升高至少 2 mm、外部支撑小于 0.02 N、两指各大于 0.02 N 定义合格持握，停腕后要求连续 10 s。

| 手 | impratio | 停腕后合格持握 | 最大升高 | 最大穿透 | 结果 |
|---|---:|---:|---:|---:|---|
| 左 | 10 | 1.08 s | 3.022 mm | 0.7982 mm | 未通过 |
| 左 | 100 | 未进入停腕 | 2.567 mm | 0.8028 mm | 4.74 s 触发原 0.8 mm 穿透停止 |
| 右 | 10 | 0.09 s | 3.665 mm | 0.7669 mm | 未通过 |
| 右 | 100 | 0.93 s | 3.260 mm | 0.7439 mm | 未通过 |

左手候选在抬升阶段的最长合格无支撑时间为 0.14 s；右手候选包含抬升阶段为 1.04 s。所有采样自碰撞峰值为零，未出现非有限状态。右手改善但不足 10 s，左手违反穿透验收，不能将候选作为已验证修复或替换默认设置。接触求解敏感性得到整手验证，但长时持握仍未解决；需要进一步区分抓持旋转、力方向变化和补紧触及穿透余量。每组一次复测，不代表统计成功率。

复现：对 side=left/right、profile=elliptic10/elliptic100，运行
```bash
python scripts/rigid_pebble/run_antipodal.py --side "$side" --plan-name com0 --solver-profile "$profile" --grip-target .75 --lift-seconds 3 --post-gate-seconds 18 --maintain-force .525 --max-indent-mm 4 --stationary-hold --run-label "com_solver_${profile}"
python scripts/rigid_pebble/summarize_slow_hold.py --run-label "com_solver_${profile}"
python scripts/rigid_pebble/render_antipodal.py --grip-target .75 --run-label "com_solver_${profile}"
python scripts/rigid_pebble/compare_hand_solvers.py
```
证据：docs/evidence/rigid_pebble/com_solver_comparison.json，以及四组 com_solver CSV/result.json。视频使用保存的真实物理状态，2 倍慢放，红/青标记为拇指/食指实际接触与施加给石子的力，绿点为质心。候选左手视频终止于穿透停止时刻，不能把后续画面停留算作继续持握。
