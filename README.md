# OMI：天机机械臂 Human-in-the-Loop RL

## 统一插接项目基线

本工作区是 OMI 插接项目的统一开发基底。项目以真机强化学习代码和运行链路为主体，后续将同一插接任务的 ShapeForge 感知、资产与仿真能力逐步迁入本仓库。StereoTacFormer 属于 OMI 真机策略线，已有真机验证经历；ShapeForge 中的 Flow Matching+RL 属于仿真策略线，当前只有仿真验证记录，不能据此视作已通过真机验证。

迁移保留两个策略家族自己的观测和动作接口。当前已为 Flow Matching+RL 与 StereoTacFormer 建立可发现的插件入口，算法源码继续通过旧路径实现，便于保持已有训练和真机入口。目录整理不扩大算法的验证范围。大体量原始数据、检查点、标定和厂商 SDK 仍留在 Git 之外的本机/私有存储。

新项目的目录与来源映射见[统一插接项目迁移方案](docs/architecture/unified-insertion-project.md)。
本次复制与 StereoTacFormer 插件接入范围见[2026-12-17迁移记录](docs/architecture/migration-log-2026-12-17.md)。

[SpacePilot用于BC/RL采集与在线交互](tutorials/spacepilot_hil.md)：原手柄默认保留，显式 `--input-device spacepilot` 切换；先逐键配置并预览。

[2026-10-17 开发快照](docs/oct17_development_checkpoint.md)：SpacePilot、AprilTag跟随/标定、异步RL接入及起停响应诊断。当前先保存基线，未调整底层停止策略或阻抗参数。

[SpacePilot 机械臂增量控制](tutorials/spacepilot_control.md)：独立终端入口，支持平移/旋转独立 scale，真机方向与手感待验收。

[SpacePilot 六自由度物体操控](tutorials/spacepilot_pose.md)：`bash scripts/spacepilot_pose.sh`，前 +X、左 +Y、上 +Z，实体 1/2/3 切换模式；独立可视化，尚未接入机器人控制。

ROS采集与新看板：[传感器教程](tutorials/sensor_collection.md) · [SDK原生看板](tutorials/sdk_native_dashboard.md)。
历代录包 RViz 回放：[三包与完整命令](tutorials/rviz_representative_bags.md)。
换机器前必看：[额外拷贝/重新安装清单](tutorials/machine_transfer_checklist.md)；Git不包含SDK、bag、基准和模型资源。
本机大数据存储：[local 外置与恢复](tutorials/local_data_storage.md)。部分历史目录通过软链接读取移动盘；当前 RL live 和运行环境保留本机。

本项目的目标是在**天机 Marvin 机械臂**上建立真实机器 Human-in-the-Loop 强化学习系统。正式代码、设备适配、任务配置、数据与实验记录统一放在 `omi_proj/`。参考项目保留在兄弟目录：`hil_serl_projects/` 提供 HIL-SERL 与 LeRobot 实现，`cooking_proj/` 提供天机实机控制经验，`TJ_FX_ROBOT_CONTRL_SDK/` 提供厂商 SDK。

这个工程起步于天机 Marvin 机械臂的真机强化学习实验，之后围绕同一插接方向发展出仿真和更成熟的真机策略。早期 MuJoCo 到达实验仍保留作历史基线。StereoTacFormer 已从发布包接入此工程，来源版本有真机验证经验，当前副本完成离线检查。ShapeForge 的 Flow Matching+RL 按仿真验证版本管理，插接仿真环境待迁入。项目文档入口见[文档总目录](docs/README.md)。

运行无硬件仿真测试：

```bash
cd omi_proj
bash scripts/setup_sim.sh
source scripts/env.sh
python -m pytest -q
python -m omi_hil_rl.sim.smoke
```

运行带脚本接管的 A 臂 SAC 训练试验（CPU 版 PyTorch；输出到忽略版本控制的 `data/`）：

```bash
source scripts/env.sh
SCENE="$OMI_TIANJI_SCENE"
.venv/bin/python -m omi_hil_rl.sim.preflight --scene "$SCENE"
.venv/bin/python -m omi_hil_rl.training.sim_train --scene "$SCENE" --steps 1500
.venv/bin/python -m omi_hil_rl.training.validate_recording data/sim_runs/latest/transitions.jsonl
.venv/bin/python -m omi_hil_rl.training.sim_eval data/sim_runs/latest/policy.zip --scene "$SCENE" --episodes 10
MUJOCO_GL=egl .venv/bin/python -m omi_hil_rl.sim.visualize --scene "$SCENE" \
  --checkpoint data/sim_runs/latest/policy.zip
```

训练脚本会保存策略、经验池、逐步 transition 和评估指标。训练时的自动“接管”由脚本教师模拟；真人键盘示范可通过 `sim.keyboard_teleop` 录制，再用 `--demo-recording` 导入经验池。SAC 训练层用 Stable-Baselines3 做仿真验证，实机阶段仍计划以 LeRobot HIL-SERL 为主训练基础。

当前 A 臂 MJCF 任务训练 1500 步后，在独立的 30 个随机初始状态评估回合中全部成功。这个结果只证明简单仿真任务的闭环，不预测真机效果。仓库提供 [静态验证图](docs/evidence/a_reach_policy.png) 和 [MuJoCo 动画](docs/evidence/a_reach_policy.gif)。

下一阶段需在现场核对模型与 A 臂关节、TCP 和工具，完成只读反馈、受限控制、相机时间同步和真人示范验收，再接入 LeRobot 的 SAC actor/learner。
