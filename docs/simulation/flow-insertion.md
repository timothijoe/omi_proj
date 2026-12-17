# Flow Matching 局部插接仿真

当前迁入的是 ShapeForge 中 Flow Matching 使用的局部三轴 MuJoCo 插接环境。代码位于 `src/omi_hil_rl/sim/flow_insertion/`，场景由 OMI 工程内的构造器生成。

观测为 15 维局部状态，包含夹具坐标中的误差、速度、七个柔顺垫位移、保持步数和轴向进度。默认动作是归一化的三轴滑台增量，分别控制横向、竖直和插入方向。角度环境扩展为 21 维观测与六轴动作，另有五段未来动作包装器供实验调用。仿真使用 MuJoCo 实际碰撞网格与接触，不代表真机夹持、相机或触觉已经通过 sim-to-real 验证。

执行单步 smoke 和一段脚本专家轨迹：

```bash
cd /home/linux/dec_ws/omi_proj
.venv/bin/python scripts/sim/smoke_flow_insertion.py --expert
.venv/bin/python -m pytest -q tests/sim/test_flow_insertion.py
```

Flow Matching 行为克隆、可选 Q 引导在线微调及 Flow-GRPO 续训入口也已迁入。

```bash
.venv/bin/python scripts/sim/run_flow_insertion.py --output runs/flow_insertion_trial
.venv/bin/python scripts/sim/run_flow_grpo.py --run runs/flow_insertion_trial --output runs/flow_insertion_trial_grpo
```

这些命令会在新目录保存场景、示范、权重、逐回合记录和评估结果。试运行可通过降低 `--demos`、`--il-updates`、`--rl-episodes`、`--rl-updates` 与 `--eval-episodes` 的数量缩短耗时。此仿真策略尚无真机验证。

场景构造器、网格与碰撞资产来自 ShapeForge 当前仿真配置。必要文件独立保存在 `local/sim/flow_insertion/runtime/`，该目录被 Git 忽略。场景输出记录 socket、bundle、输入场景和生成 MJCF 的 SHA-256。使用 `--assets-root` 可以指定另一份布局相同的资源根目录。

```bash
.venv/bin/python scripts/sim/smoke_flow_insertion.py --assets-root /path/to/flow/runtime
```

这一局部环境与训练入口已能在 OMI 工程内独立运行。接触插入环境已经接入，见[接触插入仿真](contact-insertion.md)。其他 ShapeForge 场景和资产生成工具仍在迁移队列中。
