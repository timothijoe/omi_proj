# A-frame insertion RL v1

Fresh multimodal BC + ensemble SAC core for the current insertion task. No legacy RL
network or checkpoint imports. See [full design](../../../docs/design/rl-a-framework-v1-20261111.md).

Implemented: explicit A-reference SE(3) actions, masked 57D state history, three RGB
views, optional local tactile fields, public frozen ImageNet visual backbone, BC,
4-critic SAC, episode/version-aware replay, offline reward relabeling, actor-only
checkpoints and strict software validation.

The task policy is **not yet trained or hardware-qualified**. `observer.py` now provides persistent sensor
subscriptions, a local human-collection dashboard, tagged-command records and one-click
grasp estimation with before/after views. See the collection tutorial. Real moving-robot
timing/command checks and live policy execution remain unqualified. `training_ready`
defaults false. The observer opens no SDK connection and publishes no robot action;
it sends per-run stop/phase events to the existing manual sender. Synthetic smoke
artifacts are not trained robot policies.

`force.py` reuses direction-memory friction compensation, supports optional residual
payload models, explicit versioned free-space tare, and retains raw/corrected A wrenches.
The dashboard's primary calibration button prepares a visual grasp then collects a new
static zero; both are committed together. Failed stages retain the previous pair.
SDK4.8 free-space motion cross-check showed lower residual force with the old friction
parameters, while absolute load/moment calibration remains unqualified. Force rewards
and training stay disabled. No calibration operation plans robot motion.

Night update: `actor.py` now provides a default-shadow frontend and a separately gated
execution interface; `learner_worker.py` provides explicit, closed-episode asynchronous
updates with immutable actor lineage and between-episode reload. These are software
interfaces, not a trained or hardware-qualified task runner. No real learning worker was
started. `observation_wire.py`, `execution.py`, `timing_profile.py`, `timing_analysis.py`
and `audit.py` cover transport, ownership/freshness, unqualified timing candidates and
read-only collection checks. See the [night handoff](../../../docs/design/a-insertion-overnight-20261111.md).

From the repository root:

```bash
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -m omi_hil_rl.a_insertion.cli inspect
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -m omi_hil_rl.a_insertion.cli smoke \
  --synthetic-vision --output local/a_insertion/new_smoke
```

Real visual mode requires an explicit official ResNet18 checkpoint; it never silently
initializes random visual features. Frame/action/reward contracts and file formats are
implemented in `config.py`, `contracts.py`, `replay.py`, and `data.py`. All recorded
transitions use actual accepted actions, N+1 real observations and versioned outcomes.

## 10 Hz 多频率 A 点 BC

`multirate` 提供离线导出、BC 训练、逐拍推理与可选的只读影子。输入输出与版本由 `omi-a-multirate-bc-v1` 标识。已有 A 点 SAC 的 Actor、回放和实机资格使用原契约。

- 每拍沿用经校正和 A 区域投影的腕部、头左和头右 RGB（各 128×128）。冻结 ImageNet ResNet-18，三视角独立投影并拼接。GRU 每拍从最近最多十个真实时刻重算；逐拍推理缓存每拍的视觉与机器人特征。新回合、重夹、tare 或时序断档重新开始窗口。
- 每个 100 ms 区间分成十个 10 ms 子区间。从原生反馈构建 A 系 wrench、twist、跟踪误差、当时生效的回执动作和力可信标志，共 25 维。各通道仅汇总有效值；同一小区间的多个真实样本取均值，空位显式掩码。训练集拟合归一化。因果卷积汇总每拍内的变化，另一 GRU 汇总十拍。归档开始时摩擦方向的转折点不完全可恢复，双边界推断分歧处屏蔽力通道。
- 最新一拍内的每指五路独立触觉按三个等时子区间汇总，保留逐指、逐通道掩码。共享触觉卷积 + 短 GRU 输出每指 32 维。视觉 128、状态 128、触觉 64 拼接，映射到 256 维，再输出六维有界 A 增量。导出标签及物理限幅来自采集契约。软件影子不发送控制命令。

新采集沿用原录包器的回合窗口与 `--require-raw-bag`，保留 SDK 原始关节、外力矩、参考关节和接收回执，以及双指各字段的原始话题。训练导出使用已记录的 A 区域 RGB；单独复制旧的 10 Hz episode.npz 无法重建 100 Hz 反馈。

在仓库根目录运行。导出需要 ROS 序列化和本地 MCAP 插件，但不启动 ROS 节点。为每次新实验选择独立目录。例：

```bash
source scripts/env_ros.sh
export PYTHONPATH="$PWD:$PWD/src:$PYTHONPATH"
run=local/a_insertion/rl_formal_20261119_01
exp=local/a_insertion/my_multirate_bc
.venv/bin/python -m omi_hil_rl.a_insertion.multirate.export --run "$run" --output "$exp/data" --workers 4
.venv/bin/python -m omi_hil_rl.a_insertion.multirate.split --data "$exp/data" --held-grasp 73 --output "$exp/split.json"
local/cuda-env/bin/python -m omi_hil_rl.a_insertion.multirate.train --device cuda --data "$exp/data" --split "$exp/split.json" --backbone local/vendor/vision_backbones/resnet18-f37072fd.pth --output "$exp/full"
.venv/bin/python -m omi_hil_rl.a_insertion.multirate.replay --data "$exp/data" --checkpoint "$exp/full/policy.pt" --report "$exp/replay.json"
```

`split` 默认只选带成功标签且纯人工的回执区间。按阶段复盘后可在同格式计划中逐区间指定阶段，空字符串为排除；`approach` 限于已核验的纯策略接近区间。所有同一夹持版本的回合须在同一组。仅凭回合终端成功不足以把此前策略前缀标为示范。跨 run 时夹持 ID 的命名空间须单独处理，本导出入口一次处理一个 run。

对照参数：`--human-only` 在既定阶段计划上移除全部策略前缀并保持更新预算；`--last-only` 每个反馈通道仅保留每拍最后有效子区间，触觉不变；`--single-image` 只使用当前三视角 RGB，机器人历史不变。训练输出含完整冻结骨干、归一化、Actor、来源哈希、训练统计和逐回合预测。

应用接口 `multirate.model.CachedPolicy.load(path).step(...)` 返回归一化六轴 A 增量，乘检查点的 `contract['action_scale']` 得到米和弧度。已运行的观察进程不会自动换模型。已有观察端入口新增可选参数 `--multirate-shadow 路径 --multirate-shadow-device cpu`，仅在采集端已有活动回合时写 `multirate_shadow_*.jsonl`。影子任务忙时跳过该拍并记录计数，结果不发布到动作话题。

### 多频率 BC 单回合验收入口

观察端的 `--native-packets` 在活动回合的观测包中附加原生机器人和触觉子区间、回合 ID 与力零点 ID。普通包沿用原格式。该选项和 `--multirate-shadow` 都要求当前零点有效才能开始。观察端本身不拥有动作话题。独立验收会话使用 `online --evaluation-only --physical-start-only --native-packets` 并保留原始录包。

Actor 的 `--multirate-bc --checkpoint` 读取固定 BC 权重。只有匹配的活动回合、夹持版本、力版本和零点才能参与推理。缺测或过期帧停止策略输出，Menu 仍由原手柄通道接管。该入口沿用原 ExecutionGate、TCP 换算、输入所有权和终止逻辑。实机执行沿用原 qualification 检查，并要求记录中 `multirate_bc` 为真、实体 1 开始、原始录包、双向夹爪及显式单回合许可。许可需绑定当前 run ID 和权重 SHA256；同一许可不能用于第二个回合。离线训练或归档回放均不产生该许可。

已训练的多频率 SAC 候选可沿用原生观测包做只读影子。使用 `a_insertion_collect.sh shadow --multirate-bc` 并传入 run、checkpoint 和独立输出目录。检查点角色为 `offline_native_sac_candidate` 时，执行入口拒绝 `--execute`；影子仅写预测日志，不接手手柄。
