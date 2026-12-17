# Mineral V3 左手局部减薄与基座位置 · 2026-12-14

原4096姿态，零侧摆，单凸包，0.8 mm 门槛。运行 .venv/bin/python -m morphlab.combo 和 .venv/bin/python -m morphlab.comboreport。用 ridge0/2/3.mjb 分别沿掌局部 X 修改 body 29 安装位置；只做运动学碰撞评估，未改原手。基准逐姿态与 audit 一致。
![三项比较](combo.png)

[数据](combo.csv)。沿用 MORPHLAB_THIN.md 的近距代理和60 mm单点外切球。lost按原样本号及指对统计，表示原关节角下不再满足候选条件，非重新规划后不可达。减薄3 mm配合−4 mm使超限率最低35.50%，但丢25个原候选，球间隙5.79 mm。优先复验单减薄2和3 mm，均保留原77对。最大跨度是采样几何值，不等于实际载荷能力。

P0标准台重力、三维接触力、持续力、指尖稳态已通过；有限盘原始瞬时力、冲击峰值尚不适用，未将标定自动移植至V7训练。见 MORPHLAB_P04.md。
