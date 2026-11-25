# Isaac分阶段合同下的BC／规则反馈RL重训

2026-11-23，用户授权先排查143收尾，再重训。主事实与完整证据见[ShapeForge能力记录](../../../../../omi_shapeforge/docs/agent/simulation/evolution/staged-retraining.md)；[阶段经过](../../../../../omi_shapeforge/docs/chronicles/2026-11-23-shutdown-audit-staged-retraining.md)单独保存。

本仓库新增`isaac_rule_feedback --preset staged-retrain`，登记2训练＋1验证、BC3000更新、3回合RL及1700／1701两条固定无接管测试；学习器、经验池与检查点复用已有实现。学习前冻结新合同，不导入旧经验；原规则恢复合同和policy／scripted_intervention来源保留。

规则示范3/3成功，训练792条、验证391条。BC选第2800步；Critic896、Actor384更新，在线925条，真人0。接管训练2/3；无接管BC 0/2、最终RL 0/2。独立续训及最终网络／优化器／经验池重载核查通过，冻结编码器未变化。

本轮所有原生阶段与worker退出0，收尾回执完整；历史143仍未定位信号发送者。小样本、不同数据预算、固定附着及仿真真值反馈限制保留；不与旧合同成功率合并，不宣称真机能力或因果算法提升。
