# 2026-11-21：新接触资产接回视觉训练

兄弟仓库创建独立SIM-OM001-OS001-r03，原mesh不改；局部和机械臂规则接触插入／退出已通过。本仓库的配置、环境工厂、规则采集、BC、SAC和续训入口支持 `sim-contact-insertion-v1`，与旧预插入任务合同隔离。

新规则数据10回合／1746条。400次BC在pre-tanh均值空间学习，选择第375步；验证动作MSE约0.0006855，测试动作MSE约0.0009626。混合SAC使用每批8条规则＋8条在线经验，完成实际更新、权重回用与新进程恢复。计数以[清单](../../../../../omi_shapeforge/manifests/contact_simulation_asset_20261121.json)及运行报告为准。

留出闭环仍0/2成功，当前策略约51mm处的姿态偏差／卡滞未解决；规则成功与视觉策略成功分开报告。新BC梯度测试覆盖饱和动作轴的恢复，旧无接触序列化／训练接口回归保持。

模型、视频、重建／训练／续训命令见[新教程](../../../../../omi_shapeforge/tutorials/contact_simulation.md)，接口与限制见[能力文档](../evolution/contact-simulation.md)。
