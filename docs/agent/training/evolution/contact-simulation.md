# 新接触资产的视觉训练合同

2026-11-21新增 `sim-contact-insertion-v1`。ShapeForge创建独立SIM-OM001-OS001-r03，原V3／r04保留；局部接触循环和真实URDF规则插入／退出已通过。`ShapeForgeConfig`、环境工厂、规则采集、视觉BC和SAC训练入口已接新任务。

观测仍是两路真实RGB十帧历史＋state／tactile padding，动作是世界系6D TCP增量。新观测／奖励合同与原预插入分离，旧配置序列化和checkpoint兼容性保持。成功由台阶深度、横向／角度误差、实际肩部接触和连续3次稳定共同定义；终止失败不会记录为成功示范。

规则数据10回合／1746条，训练／验证／测试1046／349／351条，初态为每关节±0.0005rad的小扰动。新任务BC拟合pre-tanh均值，避免动作饱和后梯度消失；原任务仍沿用旧损失。400次BC更新，验证动作MSE 0.62289→0.0006855，选第375步；留出动作MSE约0.0009626。初始探索std=0.01。

SAC冻结BC编码器、预热8次Critic，Actor学习率1e-5、模仿权重10，每批16条由规则／在线各8条构成；新进程续训沿用保存的设置。实际更新与replay计数见[验证清单](../../../../../omi_shapeforge/manifests/contact_simulation_asset_20261121.json)。

视觉策略在两个留出初态上仍未稳定满足到位条件；诊断显示约51mm处发生姿态误差积累／卡滞，不能把低动作误差或规则成功当作策略成功。模拟卡滞力较大，后续还需力限／恢复与纠偏数据。未接硬件或修改原始mesh。

采集清单最初仍列了旧rule_teacher的源码哈希默认项，实际controller为 `align-insert-contact-v1`。已在数据目录追加 `source_provenance_addendum.json` 登记实际contact_teacher／environment哈希，原样本与dataset.json保持不变；生成器已修正后续记录方式。

观看与运行见[接触仿真教程](../../../../../omi_shapeforge/tutorials/contact_simulation.md)。
