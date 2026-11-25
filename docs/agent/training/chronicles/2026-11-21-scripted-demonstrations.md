# 2026-11-21：规则示范辅助视觉训练

新增 MuJoCo 专用 `scripted_demo`／`scripted` 来源、只读示范采样器、BC 初始化与规则／在线混合 SAC。16 段预插入老师轨迹共824条，8／4／4回合分为训练／验证／测试；训练393条用于梯度和混合，验证180条选模，留出251条不入训练。

正式版本完成200次BC更新（验证动作MSE 0.6315→0.04457），再以冻结BC编码器、8次Critic预热、模仿权重1运行SAC。首次16次SAC更新后，独立进程续训到20次；共397条在线策略经验，规则数据保持独立，真人样本为0。每批16条中规则／在线各8条，完整checkpoint重载动作一致。BC和SAC后的四个留出闭环初态均未成功。

规则及相机行为、来源隔离、失败排除、split和哈希测试8项通过；相关已有回归53项通过、2项跳过。观看与命令见[教程](../../../../../omi_shapeforge/tutorials/rule_demonstrations.md)，机制见[规则示范纪传](../evolution/scripted-simulation-demonstrations.md)，精确哈希见[清单](../../../../../omi_shapeforge/manifests/rule_demonstrations_20261121.json)。

数据和训练目录为 `/data/omi_runtime/runs/scripted_preinsert_20261121_v1`、`rule_assisted_train_20261121_final`。调试 `rule_assisted_train_20261121_v1` 保留。仍是无接触预插入，不是已经学会真实插接。
