# MorphLab · 灵巧手拓扑与抓取研究交接

[平台开发规格](docs/MorphLab_Platform_HandOff.md) · [20 种拓扑](docs/MORPHLAB_P41.md) · [规划预算](docs/MORPHLAB_P42C.md) · [动态筛选](docs/MORPHLAB_P42D.md)

## 快速开始

在 Linux x86_64 上使用 CPython 3.12、系统 C 编译器（cc）和 Git。以下命令从项目根目录运行，无需 GPU、Isaac Lab、私有数据目录或已有的 rr.so。使用已有 checkout 时先切至对应分支，勿在有未保存修改的目录中覆盖文件。

```bash
git clone --depth 1 --branch codex/morphlab-p42d https://github.com/Jiahe-Zhao/Evolution-Hand.git
cd Evolution-Hand
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-morphlab.txt
python -m morphlab.reproduce stats
python -m morphlab.history
python -m morphlab.reproduce audit
```

使用 uv 时可改用 `uv venv --python 3.12 .venv` 和 `uv pip install -r requirements-morphlab.txt`，随后激活环境。只做数据复算时 stats 与 history 仅需 Python 和 NumPy。

|命令|做什么|成功标志|
|---|---|---|
|stats|用 20 个原始批次重建 P4.2D 主试验和复验，与逐例和汇总表对照|PASS stats|
|history|重算 P3.7、P4.2、P4.2B、P4.2C 的指定表。浮点表格误差容限 1e-12|四个 PASS|
|audit|包含 stats，按本机 MuJoCo 头文件编译扰动测试，重建 20 个模型及 80 段动作，复跑 96 个组合与 448 条候选|96 448 和 PASS audit|
|full|从空批次目录重跑 P4.2D 四轮物理实验，比较两个逐例表与汇总表，再运行模型与抽样检查|PASS full|

完整复现可用 `MORPHLAB_WORKERS=8 python -m morphlab.reproduce full`。默认 4 个进程。上述验证脚本在临时目录写入并清理，不更新仓库中的基准。不要启用 Python -O。原始研究脚本会读写固定目录，开发新实验时请在独立副本中操作。严格抽查包含浮点文本比较，不同 CPU 或数学库可能有末位差异，应先核对环境和实际差值。

## 开发时从哪里开始

- `morphlab/p40.py` 生成结构和关节角色，`p41.py` 验证模型。H53 表示共 5 指、普通指 3 节。H6 系列含 1 根拇指，区别于 P1 双拇指。
- `morphlab/p42d.py` 的 paths、preview 和 task 分别生成预抓、做短时物理预测、选择并验证。独立调用前先在根目录执行 `python -m morphlab.build_rr`。C 代码见 `morphlab/p33rr.c`。P4 只引入扰动函数，无需加载 P3 皮肤。
- `results/p42d/` 包含对象、原始记录、统计和图。主试验 1800 例 B192/guard 九项全过 142/153，独立 600 例为 77/82。详见交接规格第 8 节。批次中的候选行不能直接作为全部试验的分母。
- 旧 P3 形态生成器可在独立副本中运行 `python -m morphlab.prepare_p3` 从 XML 构建本机 MJB 模板。查看 `morphlab/p33hand.py` 与 `p33evo.py`。这不是 P4 的统一进化接口。
- `docs/MORPHLAB_*.md` 为历史研究记录。完整复现范围是上述命令。P0–P3 的其余脚本和精选数据供移植参考，未包含所有 GPU 训练环境、历史中间模型、候选缓存和视频。部分历史相对链接仅在原实验机存在。原绘图脚本可能需要 Pillow 和 macOS 字体，基准复算不调用它们。平台和网页开发计划见交接规格。

![P4.2D 对比](results/p42d/comparison.png)
