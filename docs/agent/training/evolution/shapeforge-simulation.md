# ShapeForge 双相机仿真训练

2026-11-21 新增独立入口 `scripts/train_shapeforge_sim.sh`，将兄弟仓库 ShapeForge 的真实双臂 URDF／V3／r04 MuJoCo 环境接入本项目现有视觉 SAC、单帧录制、磁盘 replay、learner 和权重发布接口。两个仓库分别维护仿真与训练，通过源码路径组合。

本版按回合交替采集／训练，头部和腕部输入均来自实际渲染；`state`／`tactile` 全零 padding。保留 current9stack 的十帧格式和 mask，使用已迁移的 ImageNet backbone，新建策略与经验池。物理语义由 `training/shapeforge_config.py` 的独立仿真合同定义，无法直接载入旧真机策略或 replay。网络中目标／TCP 真值没有作为隐含状态输入。

`training/shapeforge_train.py` 复用 `EpisodeSpool`、`FrameWriter`、`TransitionReplay`、`run_learner`、`SAC`、`publish`、`load_actor`，完成从采集到梯度更新再到新策略采集的链路。新仿真入口显式 `--resume`；原真机 CLI 的恢复规则不变。没有调用 ROS transport／机器人 SDK。

正式训练与独立进程续训累计 300 条经验、20 次 SAC 更新，Actor 版本 0→8→16→20。两路图像分别消融均影响实际策略输出，两路视觉投影、历史 stem 和 Actor 头均更新，checkpoint 重载动作差为 0。独立评估未成功；不将少量更新写成任务已学会。

环境使用 MuJoCo 3.15、Torch 2.6+cu124 和 SB3 2.7.1；专用 `sim-train` extra 与 requirements 保留 CUDA 12.4 基线，不改变旧 `train` extra。场景固定模块到 TCP，接触关闭，实际夹持／工具／相机标定和弹性插入未验收。

完整说明、命令和数据位置以 [ShapeForge 教程](../../../../../omi_shapeforge/tutorials/dual_camera_training.md)及[场景与合同](../../../../../omi_shapeforge/docs/agent/simulation/evolution/visual-training.md)为准；本项目入口见[教程](../../../../tutorials/shapeforge_sim_training.md)。
