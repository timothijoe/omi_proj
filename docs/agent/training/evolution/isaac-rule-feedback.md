# Isaac规则反馈BC/SAC试验

2026-11-22，按用户要求把规则接管作为反馈来源，实际接通当前WG-r10＋OM-r08、右臂停放场景的RL。环境与观测由[ShapeForge记录](../../../../../omi_shapeforge/docs/agent/simulation/evolution/isaac-rule-feedback-rl.md)维护；本页维护学习器和数据路径。

## 实现

新增`training/isaac_client.py`与`isaac_rule_feedback.py`。复用现有`hil.networks.Actor/SAC`、`EpisodeSpool/FrameWriter`、`ScriptedDemonstrations`和`TransitionReplay`，不修改SAC算法。新合同显式允许Isaac规则来源；`fake/ros`不会因此获准把规则数据标成真人。规则示范与在线接管分开保存，在线规则动作的准确来源列独立于旧human mask。

Isaac worker和训练器隔离解释器/CUDA依赖；策略观测只有双RGB历史、有效性掩码及state/tactile零padding。当前视觉编码器使用已有ResNet10初值并冻结，BC/SAC更新策略头和Critic；不是synthetic-test编码器。

接管在初始对准阶段启用，随后按横偏、角度、接触力和停滞进行切换。保存策略请求、实际动作、来源、策略版本、时间和终止原因。SAC批次混合在线经验和规则示范/纠偏；Actor带BC保护。关闭接管评估不写replay，不请求老师。

## 固定小规模协议

训练示范500/501，共441条；验证示范520，共220条。BC执行1000次更新，仅按验证MSE选择第700步。独立评估700/701，在线RL1000/1001/1002。Critic预热32次，每个在线回合更新64次，Actor/Critic更新比1:2，gamma=0.995、BC权重10、Actor学习率1e−5。旧几何/旧策略成功率不移植。

BC无接管结果0/2：seed700在约5.20 mm触发0.05 mm侵入保护，seed701在约21.00 mm触发10 N采样力停止条件。损失下降不等于任务成功。RL和续训结果见下节。

## 保存与续训

`learner.pt`包含Actor、Critic、target、温度、优化器和RNG状态；`actor.pt`供采集/评估。每个完整在线回合后检查点和经验池落盘；`--resume`在独立进程读取，校验合同、重载权重一致性并继续增加更新数。

当前验证针对完整回合检查点恢复，不承诺任意进程崩溃都能无损恢复。原始反馈始终保留scripted来源，本轮没有真人操作数据。

复现入口见[教程](../../../../tutorials/isaac_rule_feedback.md)，运行根`/data/omi_runtime/runs/isaac_rl_20261122/study/`。

## 已执行结果

先执行2回合，再由独立进程恢复并执行第3回合。训练回合如下，策略版本是采集时的Critic更新计数：

| 回合 | 采集版本 | 总步数 | 规则/策略动作 | 接管下到位 | 更新后版本 |
| --- | --- | --- | --- | --- | --- |
| seed1000 | 32 | 304 | 104/200 | 是 | 96 |
| seed1001 | 96 | 229 | 160/69 | 是 | 160 |
| seed1002（续训） | 160 | 195 | 104/91 | 否，保护停止 | 224 |

共728条在线经验，Critic224次、Actor96次、温度96次更新；每轮Actor参数最大变化非零。完整检查点恢复后，Actor/Critic/target及三个优化器状态逐值一致；经验池重新打开后来源计数保持规则368、策略360，没有真人标签。

无接管评估仍为0/2。seed700在38.857 mm、17.460 N时停止；seed701在44.372 mm、14.489 N时停止。两回合没有老师查询，没有动作替换，不写入replay。BC同初态的终止深度为5.205/20.998 mm，但两者成功率均为0，不能以推进深度代替自主成功。

[全局验收登记](../../../../../omi_shapeforge/manifests/isaac_rule_feedback_20261122.json)与运行目录保留全部失败/成功数据、阶段命令退出码和权重。五个受监督阶段子进程均退出0；两个外层工具会话的143收尾状态另存，不冒称全部进程都正常退出。此次验证了闭环与完整回合续训，不是大样本性能或硬件迁移验收。
