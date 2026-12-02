# AX50 刚体触觉手接入全部 22 个基础场景

2026-12-03 操作验收进展：16 拨闩开盖已完成当前刚体手左右手正反例，4/4 通过，见 [实际操作记录](TASK16_AX50_RIGID_20261203.md)。下文 44/44 仍指接口验收，不能扩展为全部任务成功。

2026-12-02。22 个场景均有 AX50 左右手、六轴腕、27 维 canonical 动作、实际刚体接触触觉和 reset 接口。未训练、未改手型，未覆盖已通过的捏石和搬运控制器。此次交付是场景与接口适配，不是 22 个完整操作任务成功。

## 使用

在仓库根目录按 PORTABLE_NEWTON_SCENES.md 安装依赖和解压资产后：

```bash
python scripts/run_scene.py --list
python scripts/run_scene.py ax50-16 --side left
python scripts/run_scene.py ax50-16 --side right
python scripts/validate_scenes.py --group ax50
python scripts/validate_ax50_all_scenes.py
```

`ax50-01` 至 `ax50-22` 全部默认刚体触觉手，单次命令进行加载、0.5 s 物理推进和 reset；不是固定动作演示。数字 ID `01` 至 `22` 的 CLI 仍是旧基础手，保留用于对照，不能误用。`create("16")` 这一 Python API 则明确表示 AX50，与 `create("ax50-16")` 等价。

原 8 个场景 02/04/05/07/13/14/16/17 额外保留 `--physics soft`；其余 14 个不提供软体回退。注册表统一写 `backend=ax50_rigid`，用 `supports_soft` 标明可选历史软体路径，避免把类名或模块来源误当成实际求解器。

```python
from portable_runtime import bootstrap
bootstrap()
from ax50_rigid.scenes import create

hand = create("ax50-16", side="left", wrist="six_axis")
obs = hand.observe()
hand.set_targets(obs["joint_position"])
hand.advance(0.01)
obs = hand.observe()
print(obs["scene"])
print(obs["objects"]["body_names"])
print(obs["objects"]["static"]["shape_names"])
print(obs["tactile"]["external_window_mean_force_on_body_N"])
hand.reset()
```

动作仍按 `action_names` 对应；平移单位 m、旋转 rad。触觉单位 N、世界坐标系，来自真实求解器接触。活动物体位姿在 `objects.body_pose_xyzw`，固定几何在 `objects.static.shape_pose_xyzw`；静态树枝场景没有活动物体 body，也能读取树枝几何位姿。场景会返回全部 body 位姿。没有接触时触觉为零。

默认初始手位用于安全加载，通常在 (.25,.25,.35) m；石锤沿用专用安装朝向。该初态不表示已摆到抓点。后续操作控制器需要按场景设置手腕安装位姿、接近路径和任务判据。左右手使用同一物体场景，不自动镜像非对称物体。

## 场景清单

| ID | 场景 | 对象接入方式 |
|---|---|---|
| 01 | 抓枝承重 | 通用资产抽取 |
| 02 | 枝上采果 | 既有专用物体构建器，保留果梗状态 |
| 03 | 搬运（历史） | 通用资产抽取，纳入本轮 |
| 04 | 拨叶翻找 | 既有专用物体构建器，保留叶片回复力 |
| 05 | 装柄石锤 | 既有专用物体构建器 |
| 06 | 掌内换面 | 通用资产抽取 |
| 07 | 浅盘捏石 | 既有专用物体构建器 |
| 08 | 刮削 | 通用资产抽取 |
| 09 | 石料堆放 | 通用资产抽取 |
| 10 | 骨珠穿杆 | 通用资产抽取 |
| 11 | 石片嵌槽 | 通用资产抽取 |
| 12 | 往复研磨 | 通用资产抽取 |
| 13 | 活动提梁 | 既有专用物体构建器 |
| 14 | 软笔描线 | 既有专用物体构建器，笔毛关节仍是物体的一部分 |
| 15 | 旋拧螺帽 | 通用资产抽取，保留 screw_lead equality |
| 16 | 拨闩开盖 | 既有专用物体构建器 |
| 17 | 多指按键 | 既有专用物体构建器，保留按键弹簧 |
| 18 | 持机点选（历史） | 通用资产抽取，纳入本轮 |
| 19 | 薄卡分拣 | 通用资产抽取 |
| 20 | 扫描器读码 | 通用资产抽取，恢复 130 N/m 扳机弹簧 |
| 21 | 倾倒 | 通用资产抽取，保留杯、碗和 30 个颗粒 |
| 22 | 夹具按压 | 通用资产抽取，恢复双侧 90 N/m 弹簧及原行程外回复项 |

既有专用构建器通过 AX50 刚体 HandRuntime 使用，手部粒子数全部为零；不调用软体求解器。通用抽取仅删除 diagnostic_world 旧手子树、旧手驱动及其引用、旧整模 keyframe 和无用手网格；保留物体间显式接触对与 equality。生成 XML 放在当前 checkout 的 outputs/ax50_scene_objects，文件依赖运行时按当前源文件目录解析，不依赖实验机旧目录。并发左右手写入使用原子替换。

## 验收

证据见 [all22](evidence/ax50_all22/)。

- 22 场景 × 左右手：44/44 通过。每组实际推进 0.5 s，再测试六轴腕各自正负动作、手指响应、多次 reset 与再次推进。
- 每组确认实际左右手资产、27 个唯一动作名、canonical/native 映射、手部软粒子为零、状态与触觉有限、reset 姿态误差低于 1e-6 且触觉清零。
- 资产抽取检查：22/22，物体 world 子树、网格、几何、质量/惯量定义、关节、材料与物体 equality 未变。原 8 个场景运行时仍用其既有专用适配器，不将此抽取检查误称为 8 个专用物体构建器的逐字段等价证明。
- 螺帽：求解器实际 equality 含螺距系数 3590.3916；未把其变成两个独立自由度。
- 扳机：压入 2 mm 后回复力 −0.260 N，10 ms 后位移约 0.447 mm，reset 回零。
- 双侧夹具：各压入 2 mm 后回复力各 −0.180 N，10 ms 后位移约 0.928 mm，reset 回零。
- 树枝、螺帽、扫描器和夹具检查了实际 MuJoCo 手—物碰撞掩码存在允许配对；没有关闭自碰撞。

当前验收没有对每个场景生成手—物接触正例，也没有重写 22 个任务的控制器、成功计分、触觉策略或 PPO 环境。对象原接触材质保留，旧手—物显式配对参数不会强行转移给新手；精细操作仍需逐场景物理复测。旧软体 checkpoint、旧手动作索引不可直接复用。此次不放宽任何已有操作任务的穿透门槛。
