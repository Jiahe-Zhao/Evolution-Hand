# MorphLab · H54 自适应失败恢复

本分支从 codex/morphlab-p42d 的 a0d2747 分出，新增 grasp_lab/。其余目录不变。固定腕、MuJoCo 3.12、CPU、1 ms，使用 P4.1 XML 和 P3.3 九项测试源码。H54 使用 active-v2/validation-config.json 的尺寸与安装偏移，加载裸 XML 并不能复现实验。

## 从仓库根目录运行

需要 Python 3.12、C 编译器、Git。浏览器界面另需 Node 与 npm。建议在独立环境中运行。

```bash
git clone --depth=1 -b codex/morphlab-adaptive-recovery https://github.com/Jiahe-Zhao/Evolution-Hand.git
cd Evolution-Hand
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-morphlab.txt
cd grasp_lab
python setup_lab.py
python bench_recovery.py
python check_recovery.py
npm ci --ignore-scripts
python server.py
```

打开 http://127.0.0.1:8765 查看历史中的 C、D、E、F 四组。路径与反馈中选择 v3，依次打开 CEM、搜索夹紧力度、分阶段、自适应。单次任务内使用历史，手动开启下一轮实时重放会重新开始。setup_lab.py 从受版本控制的模型、C 源码和冻结经验种子构建本地运行目录，不依赖本机二进制或旧数据库。bench_recovery.py 使用 6 个进程，生成新的 runs/ 轨迹。reference/ 存放本次测量，adaptive/ 存放复测；轨迹 ID 每次随机生成。可用 python -m pip install pillow 后运行 python plot_recovery.py，非 macOS 需用 CJK_FONT 指定中文字体文件。预渲染视频已提供，重新录制还需要 Chrome、Playwright、ffmpeg 和 macOS 华文黑体。先启动服务再在另一终端执行 python movie_recovery.py 21,1 21,2 70,1 70,2 85,1 85,2 85,3 16,2 。

## 试验口径与结论

种子 73561，96 个新石块，ID 与本地 1824 个历史及训练石块 ID 无交集。质量 85 g，标称尺寸 50 mm，摩擦 0.8。四组共用初态、86 条成功和 760 条失败经验、冻结的 v2/v3 权重。每次 12 个候选组合、2 次预演，最多 5 次，首次九项全过即停。700 ms 撤托，再保持 500 ms。主抓取与扰动分支均限制穿透不超过 0.8 mm、滑移不超过 10 mm、末段漂移不超过 1 mm、末 100 步至少 90 步有接触。主抓取超限 C/D/E/F 分别 2/1/0/0 次，均判失败。掩码依次为持续、额外向下 0.5mg 和 1mg、±X、±Y、正负扭转。未抓稳时九项不执行，此时全零掩码不表示九次失败。

|组|首抓全过|恢复|平均尝试|最终全过|
|---|---|---|---|---|
|C v2 联合|37|21/57|3.04|58/96|
|D v3 联合|35|21/59|3.11|56/96|
|E v3 分阶段|31|25/63|3.16|56/96|
|F 自适应|31|29/63|3.16|60/96|

48、95 号初态无效，最终通过率计失败，平均次数和恢复率只统计可执行样本。恢复指首抓未全过、在第 2 至 5 次全过。四组共同首抓未全过的 51 块中分别恢复 18、17、19、21 块。E/F 首抓逐项相同（不含随机轨迹 ID）。F 相对 E 新增 8 块、丢失 4 块，恢复率差 +6.35 个百分点，配对自助法 95% 区间 −4.76 到 +17.46 个百分点。第四次累计全过 E 为 55、F 为 54，第五次为 56 与 60。优势集中在最后一次，未节省总尝试次数。summary.json 的 mean 按 C/D/E/F 排列，差值与区间用百分点或次，recovery_F-E 使用 0–1 比例。first_failed 和 shared_failed 为分母、恢复数。

## 决策逻辑

F 首抓沿用 E。后续按上次物理结果选择动作。深穿透或高重叠时先减压，后段滑落且余量足够时补紧。若未通过的主要是向下加载或单项扰动且仍有安全余量，优先尝试加力。否则换姿态，v3 在新候选上提高失败方向预测的权重。原位调压固定目标关节、接触方向和控制模式，搜索 12 个力度；下一次仍失败则换姿态。换姿态使用 6+3+3 联合搜索。每次均重置同一初态，不代表物体滑落途中实时救回。原位补紧 29 次当次成功 9 次，减压 3 次成功 0 次，换姿态 171 次成功 20 次。各动作面对的失败类型不同，不可直接比较因果效果。

## 与场景建模和进化评测线对照

共用 P4.2D 的 H54 模型来源、分支顺序和物理门槛。远端 2026-12-17 工作稿 P4.2J 在 20 种拓扑 × 32 个物体条件中考察同池 48 条候选的前四命中，旧排序 95/640、新排序 118/640。该工作稿未提交到本分支。这里固定 H54、使用新石块并依据上次结果重新生成候选，不能把两个百分比直接当作手型差距。对接时以 hand、digits、stone、pos、com、mass、D、mu 为配对键，同时记录每次路径预算、预演预算、控制器及试验序号。先用相同物体条件、同一候选池比较首轮排序，再单列允许反馈重试时的恢复率。不要把控制器补偿计作手型本身收益。当前只完成接口和指标对照，未运行跨拓扑联合评测。

视频为正常速度主轨迹，末尾显示独立复验结果。21 号滑落后换姿态，70 号负 X 推力失败后补紧，85 号减压失败再换姿态，16 号展示 E 比 F 更早通过的反例。

## 20 种拓扑 × 原始与自适应控制

[跨手型配对报告](topology/README.md) · [各手型数据](topology/hands.csv) · [同步回放](topology/paired.mp4)

本轮使用 20 份原版 P4.1 XML，冻结 Critic v3，关闭跨任务经验检索，独立比较 E 与 F。在上面完成安装和 setup_lab.py 后，直接从 grasp_lab 目录运行以下命令，无需先做 H54 单手实验。

```bash
python bench_topology.py
python audit_topology.py
python -m pip install pillow playwright
npm ci --ignore-scripts
python plot_topology.py
python movie_topology.py
```

前两条用于仿真和审核，后四条用于重新制图及视频。视频使用 Chrome、ffmpeg 和本机临时端口，不需要启动网站。中文字体默认取 macOS 华文黑体，可设置 CJK_FONT。批处理默认 7 个进程，可用 WORKERS 调整。runs/topology 保存每个配对的原始记录，重复运行从缺失的配对继续。修改模型或测试参数后应使用独立目录。不同平台浮点结果可能有差异，以本机跑出的配对记录核对回放。

## 三项结构消融与拇指独立复测

[报告、对照图与复现步骤](structure/README.md) · [四格同步回放](structure/paired.mp4) · [新石块复验](structure/independent.csv)

沿用 20 手型比较的 E 控制器与 32 个物体条件，单独改变力矩、普通指屈曲范围与联动、拇指安装。原 XML 和默认控制不变。

## H54 拇指安装二维搜索

[49 格热力图、64 块新石头的独立复验与复现步骤](mount_scan/README.md) · [同步回放](mount_scan/paired.mp4) · [配对效应](mount_scan/effects.csv)

延续结构消融使用的 H54 原始尺寸和 E 控制器。只改变拇指朝向及向掌根的位移，未改默认模型。

## H54 拇指 15° 至 30° 扩展搜索

[56 组热力图和独立复验](mount_ext/README.md) · [首抓同步对照与接触力](mount_ext/paired.mp4)

沿用掌体与拇指首段参与自碰撞的设置。+15°、5 mm 在筛选集领先，+15°、9 mm 在独立集领先，暂不替换基准。

## H54 跨尺寸复验

[200 块新石头、三档尺寸的配对统计](mount_size/README.md) · [同步回放](mount_size/paired.mp4)

固定 +15°，比较向掌根移动 5 mm 与 9 mm。三档等权通过率提高 4.67 个百分点，60 mm 的主要失败表现为滑移。
