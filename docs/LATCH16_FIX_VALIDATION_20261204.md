# latch16 PPO 修复与验证记录（2026-12-04）

> 主审查最终补充见文末；旧 checkpoint 仍不合格。本轮不是成功率提升验收。

## 1. 背景

`docs/TRAINING_REVIEW_20261204.md` 对 `scripts/nov20/ax50_rl_latch16` 的审查指出 7 类正确性问题：采样动作与执行动作/对数概率不一致、解闩奖励被持续发放、训练与评估的物理验收不一致、跨 rollout 回报累计错误、best 评估未冻结且不独立、timeout 语义不清、路径硬编码且输出目录不可配置。本次只改本 checkout，未修改手部资产、自碰撞配置或 0.8mm 穿透阈值，未覆盖任何已有 checkpoint。

## 2. 修复清单

### 2.1 采样动作 / log_prob 与执行裁剪一致

- `latch16_eval.py` 的 `ActorCritic.act()` 返回**未裁剪**的采样动作及与之匹配的 `log_prob`；`ActorCritic.log_prob(obs, actions)` 对同一动作重新计算对数概率，供 PPO 更新使用。
- 环境 `step()` 接收原始动作，内部再按 `action_ratio` 裁剪后执行；训练侧保存 raw action 与 raw log_prob，PPO ratio 使用 raw 动作计算，避免“采样时用 raw、更新时用 clip”造成的比率偏差。
- 新增测试覆盖：动作裁剪边界、raw/clip 比率一致性。

### 2.2 解闩奖励改为事件式

- 旧实现中 `ever_unlocked` 会持续发放 +0.30。新实现 `latch16_logic.latch16_reward()` 只在**首次解闩的那一步**发放 `+5`，之后不再重复；同时保留 `+15` 任务成功、`-20` 物理失败，动作平方惩罚使用实际执行动作。
- 新增测试：解闩奖励只触发一次。

### 2.3 训练/评估共享物理验收

- 新增纯 numpy 模块 `latch16_logic.py`，集中定义阈值与 `evaluate_acceptance()`：
  - 物理失败：穿透 > 0.8mm、自碰撞 > 1.0N、状态非有限；
  - 任务失败（不触发 -20）：未解闩、解闩前 lid 超过 3.0deg、hold 不足 15 步、最终 lid < 60deg。
- `latch16_env.py` 在每个物理子步通过 Warp kernel 审计真实接触：`stats[0]` 穿透 mm、`stats[1]` hand-hand 自碰撞 N、`stats[2]` hand 接触 N、`stats[3]` 解闩前 lid、`stats[4]` bolt 位移；`flags[0]` 记录解闩。接触判定使用 `shape_body` 区分 hand body，`wp.atomic_max` 聚合。
- `_audit_finite_kernel` 检查状态有限性；reset 的 settle 阶段审计结果在 settle 结束后清零，避免初始位姿穿透被误罚。
- 训练与 `eval_latch16.py` 使用同一 `evaluate_acceptance()` 和同一 `build_eval_configs()`。

### 2.4 跨 rollout 回报累计

- `train_dapg_ppo.py` 中 `cur_ret` 从迭代内移出，跨 rollout 持续累计；GAE 在 truncation 时用价值函数 bootstrap，timeout 与真正 terminated 分开记录。
- 新增测试与真实 smoke 验证：连续两个 rollout 的回报会累计。

### 2.5 best 评估冻结且独立

- BC 初始化后先做一次固定 seed 的独立评估；训练中 best 保存使用严格 `>`，评估时冻结权重（`eval()` + `no_grad`），动作取确定性 mean 后裁剪。
- checkpoint 保存元数据：`obs_dim/act_dim/hidden/use_tactile/iter/eval_seed/eval_episodes`；加载兼容旧 dict（`weights_only=False`）。
- 新增测试：评估冻结/确定性、checkpoint roundtrip、旧格式加载。

### 2.6 timeout 语义

- `info["timeout"]` 由 `truncated`、`timeout` 或 `hit_step_limit` 明确给出；训练日志单独记录 `timeout_rate`，不把 timeout 当作任务成功。
- 评估结果区分 `success` 与 `timeout`，并报告 `physical_fail_rate`、`mean_return`、`steps`。

### 2.7 可移植路径与输出目录

- `latch16_env.py`、`collect_demos.py`、`eval_latch16.py` 通过 `Path(__file__).resolve().parents[...]` 定位 checkout；`collect_demos.py` 修复了脚本目录/ROOT 计算。
- `train_dapg_ppo.py` 新增 `--out-dir`、`--demos`、`--overwrite`、`--device`，默认输出 `outputs/nov20/ax50_rl_latch16_fixed_20261204`；若目标 checkpoint 已存在则拒绝覆盖，除非显式 `--overwrite`。
- `collect_demos.py` 新增 `--out-dir/--workers/--per-worker/--seed/--max-steps`；无 demo 时返回非零。

## 3. 文件清单

修改：

- `ax50_rigid/runtime.py`：`advance(duration, dt, substep_hook=None)`，CPU 每子步后调用 hook；CUDA graph key 纳入 hook；捕获前预跑 2 步（各带 hook），捕获序列为 `step, hook, step, hook`；保留触觉窗口聚合；`reset()` 使 graph 失效并在每回合重捕获。
- `scripts/nov20/ax50_rl_latch16/latch16_env.py`：重写环境，加入子步审计、事件奖励、共享验收、可移植路径。
- `scripts/nov20/ax50_rl_latch16/train_dapg_ppo.py`：重写训练入口，修复回报累计、raw action/log_prob、独立评估、输出目录与覆盖保护。
- `scripts/nov20/ax50_rl_latch16/collect_demos.py`：路径与 CLI 修复。

新增：

- `scripts/nov20/ax50_rl_latch16/latch16_logic.py`
- `scripts/nov20/ax50_rl_latch16/latch16_eval.py`
- `scripts/nov20/ax50_rl_latch16/eval_latch16.py`
- `tests/test_latch16_rl.py`

## 4. 测试与真实运行结果

所有命令使用协调员指定的解释器：

```bash
PY=/home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python
```

### 4.1 回归测试（unittest）

```bash
cd /home/zjh/evolution_ax50_sync_20261202
$PY tests/test_latch16_rl.py
```

真实输出：

```
Ran 15 tests in 0.019s

OK
```

说明：该 venv 未安装 pytest（`No module named pytest`），按“不安装包”的约束使用标准库 unittest runner；未声称 pytest 通过。

### 4.2 Newton 环境 smoke

脚本 `/tmp/latch16_smoke.py`（临时探针，不入库）：

- reset 后观测有限、shape `(144,)`；
- 连续 20 步全部有限、物理验收可计算；
- 输出 `SMOKE_OK`；
- Warp kernel 编译约 307ms，CUDA graph 捕获成功（含新增 substep hook）。

### 4.3 接触审计探针

脚本 `/tmp/latch16_contact_probe.py` 将手指压向桌面，验证审计 kernel 读取真实接触：

```
i=06 cnt=615 handN=0.572 pen=1.2440 phys=False done=True rew=-20.009
```

说明穿透 1.244mm 超过 0.8mm 阈值，正确触发物理失败与 -20。

### 4.4 物理回归

```bash
$PY scripts/rigid_latch16/run.py --side left --mode hand --label smoke_fix
```

真实结果：

```json
{"passed": true, "stop": "completed", "max_bolt_mm": 14.8397, "max_lid_deg": 73.1386,
 "end_lid_deg": 73.1386, "max_depth_mm": 0.4605, "max_self_N": 0.0,
 "hold_duration_s": 0.61}
```

输出位于本 checkout 的 `outputs/rigid_latch16/`（gitignored）。

### 4.5 旧 checkpoint 兼容性

```bash
$PY scripts/nov20/ax50_rl_latch16/eval_latch16.py \
  --checkpoint /home/zjh/Evolution_PC/outputs/nov20/ax50_rl_latch16/tactile_dapg_v2/best_policy.pt \
  --episodes 1 --max-steps 30 --device cuda:0 \
  --out /tmp/latch16_old_ckpt_eval.json
```

- 成功加载旧 checkpoint：`obs_dim=144 act_dim=27`，观测维度保持兼容；
- 结果：`success=0 physical_fail_rate=1.0 mean_return=-20.103 steps=19`，失败原因含 `self_contact/not_unlocked/hold/lid_angle`。

进一步探针 `/tmp/latch16_old_ckpt_probe.py` 显示旧策略在第 18 步 `self=1.27N > 1.0N`、`pen=0.433mm`，`phys=False done=True rew=-20`。即旧策略确实违反新的自碰撞验收，不是加载/兼容性问题。

### 4.6 训练链路 smoke

第一次（单迭代，验证 BC→评估→PPO→best/final 全链路）：

```bash
$PY scripts/nov20/ax50_rl_latch16/train_dapg_ppo.py \
  --iters 1 --bc-epochs 1 --n-envs 1 --rollout-steps 4 \
  --eval-episodes 2 --max-steps 8 \
  --demos /home/zjh/Evolution_PC/outputs/nov20/ax50_rl_latch16/demos_latch16.npz \
  --out-dir /tmp/latch16_train_smoke --tag smoke
```

日志：`log_ratio_max=1.1e-05 approx_kl=0.0 clip_frac=0.0 eval_timeout_rate=1.0`。

第二次（两迭代，验证跨 rollout 累计）：

```bash
$PY scripts/nov20/ax50_rl_latch16/train_dapg_ppo.py \
  --iters 2 --bc-epochs 1 --n-envs 1 --rollout-steps 4 \
  --eval-episodes 2 --max-steps 8 \
  --demos /home/zjh/Evolution_PC/outputs/nov20/ax50_rl_latch16/demos_latch16.npz \
  --out-dir /tmp/latch16_train_smoke2 --tag smoke
```

iter 2 日志：`episodes=1 mean_ep_return=-0.23 timeout_rate=1.0`，证明回报跨迭代累计生效；`log_ratio_max` 为 7.63e-06 / 8e-06，PPO 比率稳定。

### 4.7 best 评估对应性

```bash
$PY scripts/nov20/ax50_rl_latch16/eval_latch16.py \
  --checkpoint /tmp/latch16_train_smoke2/smoke/best_policy.pt \
  --episodes 2 --seed 12345 --max-steps 8 \
  --out /tmp/latch16_best_eval.json
```

结果 `mean_return=-0.0288`（约 -0.03），与训练日志 iter 1 的 `eval_mean_return=-0.03` 一致；checkpoint 元数据为 `iter=1 eval_seed=12345 eval_episodes=2 obs_dim=144 act_dim=27 hidden=256 use_tactile=True`。

## 5. 未验证项 / 限制

- 未进行长训练，未声称成功率提升；本次只验证实现正确性与链路可运行。
- `collect_demos.py` 只做了 `--help` 与 `py_compile`，未真实采集新 demo；新采集逻辑会按新验收过滤。
- 现有旧 demos 可能包含旧验收下的轨迹，训练未额外过滤。
- 未修改 `scripts/nov20/ax50_latch16/latch_runtime.py` 中硬编码的 `/home/zjh/Evolution_PC` 资产路径（该路径存在且 XML 相同）；latch16 主链路已使用可移植路径。
- 未执行 git commit / push，未覆盖任何已有 checkpoint。

## 6. 复现命令汇总

```bash
PY=/home/zjh/Evolution_PC_flip/IsaacLab3/.venv/bin/python
cd /home/zjh/evolution_ax50_sync_20261202

$PY tests/test_latch16_rl.py
$PY scripts/rigid_latch16/run.py --side left --mode hand --label smoke_fix
$PY scripts/nov20/ax50_rl_latch16/eval_latch16.py --help
$PY scripts/nov20/ax50_rl_latch16/train_dapg_ppo.py --help
```


## 主审查最终复测

- 补严解闩跨门槛子步检查；几何穿透检查不再依赖接触力非零；保持时长按每个物理子步累计，跌破60度立即清零。
- 物理失败奖励固定为 -20；非有限状态返回零观测，阻止 NaN 污染 PPO。未修改手型、自碰撞、0.8mm穿透和1N自碰撞力门槛。
- 15项 unittest 再次通过；新增 `tests/test_latch16_substeps.py` GPU回归覆盖跨门槛、零力穿透、保持中断、非有限拒绝与reset，通过。
- `tests/verify_latch16_positive.py` 在原左右手成功控制器每个子步插入同一验收，左右均通过。最大穿透左0.460775mm、右0.462695mm，自碰撞峰值均0N，连续>=60度时长约1.134s。原控制器70度后静止保持0.61s，与60度以上总时长不同。
- 最终代码短程PPO两轮通过，单环境每轮4步，仅用于链路/跨轮统计检查；未更新策略时最大log概率差约1.14e-5（浮点误差）。这不是完整任务学习效果实验。
- 旧best的一个固定未见初态仍在第19控制步触发自碰撞门槛，失败。不能把旧的训练峰值当成当前物理合格成功率；也不能从单回合推断总体失败率。
- 证据：`docs/evidence/latch16_fix_20261204/`。旧checkpoint保留，未启动长训练。
- runtime 原本已有两子步CUDA Graph；本次在Graph内追加审计kernel，不是从无到有加入Graph。性能优化需另做基准。
