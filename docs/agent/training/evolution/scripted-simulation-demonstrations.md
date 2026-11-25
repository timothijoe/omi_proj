# 仿真规则示范与视觉 BC／SAC

2026-11-21 新增规则示范来源。生成器使用 ShapeForge 的分阶段预插入控制器，经实际 IK／伺服运行；所有源动作保存 `action_source=scripted` 和 `origin=scripted_demo`。仅在 MuJoCo 合同下允许这一来源，普通真人 replay 仍拒绝 scripted。

`training/scripted_demonstrations.py` 提供按 episode 切分的只读数据，核对文件／帧哈希、合同、终止、时序和 padding。它与真人池、在线策略池分开；没有伪造 human 标签。`training/shapeforge_bc.py` 通过现有 Actor 和 BC 更新函数拟合规则动作，并记录独立的验证选模、留出动作测试和闭环结果。

`shapeforge_train --rule-dataset` 先执行 BC，再初始化现有 SAC。正式版本冻结 BC 编码器、Critic 预热 8 次、Actor 模仿权重 1；`run_learner` 从规则 training split 与在线 replay 分别采样。每批 16 条时各 8 条，日志单列 scripted 数量。新增 `demonstration_batch` 别名供现有 SAC 接受规则动作的 BC 正则，旧 `human_batch` 调用保持兼容。

16 段老师轨迹均成功，共 824 条，训练／验证／测试分别为 393／180／251。BC 验证动作误差从 0.6315 降到 0.04457，但四个留出闭环初态均未成功；不得用动作拟合误差或老师成功率替代视觉策略闭环效果。

全景、相机视频、规则细节和命令以 [ShapeForge 教程](../../../../../omi_shapeforge/tutorials/rule_demonstrations.md)及[能力说明](../../../../../omi_shapeforge/docs/agent/simulation/evolution/rule-demonstrations.md)为准，精确训练／续训计数见[验证清单](../../../../../omi_shapeforge/manifests/rule_demonstrations_20261121.json)。
