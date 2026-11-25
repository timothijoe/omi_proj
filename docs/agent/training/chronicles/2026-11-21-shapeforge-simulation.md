# 2026-11-21：ShapeForge 双相机仿真训练及续训

用户要求组合两个项目并跑到训练更新。本次新增 `shapeforge_config.py`、`shapeforge_train.py` 和专用 shell 入口，调用 ShapeForge 实际 MuJoCo 双相机环境。复用现有 OMI 视觉 SAC／learner／经验池／单帧存储，新的仿真合同与真机隔离。

正式训练共 200 条、16 次 SAC 更新，独立进程续训后 300 条、20 次更新。实际采集策略版本为 0、8、16；最后发布 20。头部和腕部输入消融均影响输出，两路视觉参数和 Actor 均有更新。checkpoint 重载动作差 0。独立评估未成功，不声称策略已经学会预插入。

专用 Python 3.12 环境为 `/data/omi_runtime/envs/omi_sim_train`，CUDA 12.4 Torch 2.6、SB3 2.7.1、MuJoCo 3.15。原训练环境和历史 BC／真机 replay 未改；没有启动 ROS transport。

新增合同测试随仿真行为共 10 项通过，既有相关回归 44 项通过／1 项跳过。产物 `/data/omi_runtime/runs/dual_camera_training_20261121_final/`；[机制](../evolution/shapeforge-simulation.md)、[命令](../../../../tutorials/shapeforge_sim_training.md)、[跨仓库清单](../../../../../omi_shapeforge/manifests/dual_camera_training_20261121.json)。

当前为无接触预插入，其他传感器 padding。后续需校准工具与相机、构建接触和随机化，并做足量训练评估。
