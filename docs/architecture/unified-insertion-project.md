# 统一插接项目与逐步迁移方案

## 项目基底

新工作区从 OMI 真机实验仓库复制而来，后续真机、仿真、感知和策略插件都在这个项目里开发。项目历史按用户提供的脉络记录：先有 `omi_proj` 真机强化学习实验，之后发展出同一插接任务的 ShapeForge real2sim2real 工作，StereoTacFormer 又从 OMI 真机方向发展。已有 OMI 文档中的早期任务说明作为来源历史保留，不覆盖本项目新建立的研究脉络。

两条策略线的验证范围必须分别记录：

- **StereoTacFormer + Residual RLPD** 属于真机策略线，已经有真机验证经验。迁移优先保持现有观测处理、模型权重、profile/timing 绑定、真机执行入口和保护逻辑的一致性。
- **Flow Matching + RL** 属于 ShapeForge 仿真策略线，目前有仿真训练和成对评估记录，尚未通过真机验证。迁入仓库只保留算法/仿真证据，未来如要上真机，仍需要真实观测适配、动作转换和单独真机评测。

同属光模块插接研究不意味着网络输入或动作格式相同。各策略插件继续声明自己的数据契约、动作定义、时间尺度和验证场景。

## 目标目录

保留 `omi_hil_rl` 现有 Python 导入名，先整理包内职责，避免全仓包名重构与运行接口迁移同时进行。

```text
omi_proj/
├── src/omi_hil_rl/
│   ├── task/                       # 插接回合、结果标签及共享实验记录
│   ├── real/                       # 真机观测、采集、控制、回放和 HIL
│   ├── perception/                 # 头腕相机、标定、位姿和几何
│   ├── sim/insertion/              # 插接场景、环境和物理任务实现
│   ├── policies/
│   │   ├── stereo_tacformer/       # StereoTacFormer + Residual RLPD
│   │   ├── flow_matching/          # Flow Matching + GRPO/RL
│   │   └── bc_sac/                 # OMI 现有 BC/SAC 算法族
│   ├── hil/                        # 人工接管、动作仲裁、录制与经验池
│   └── experiments/                # 成对评估与来源/运行清单
├── ros2/                           # ROS 消息、传感器和机器人接收端
├── attention_insertion/            # 现有几何工具，后续按包内职责逐步归位
├── configs/                         # 默认运行配置与示例
├── scripts/{real,sim,train}/       # 真机、仿真、训练入口
├── tests/{real,sim,policies}/      # 原模块回归与插件测试
├── docs/                           # 项目入口、协议、实验和历史记录
└── local/, data/, models/, runs/   # Git 忽略的本机/私有资源与运行产物
```

这是迁移目标，不表示代码已全部位于这些目录。迁移过程中保留旧 CLI、导入路径或兼容包装，待新入口验证后再整理旧路径。

## 当前实现的归属

| 当前路径/来源 | 目标职责 | 验证范围 |
|---|---|---|
| `src/omi_hil_rl/a_insertion/` | `real/` 与 `task/` | OMI 真机观测、人工接管、回合记录和执行资格链。按既有真机记录核对。 |
| `/home/linux/Downloads/test1/stereo_tacformer_release.tar.gz` 中的 `src/omi_hil_rl/a_insertion/multirate/` | `src/omi_hil_rl/policies/stereo_tacformer/` 插件入口；算法实现仍留在 `a_insertion/multirate/` | StereoTacFormer 输入/Transformer/动作块和 Residual RLPD 已接入此 OMI 基底，检查点、相机 profile 和时序 profile 保留本机路径及哈希绑定。已有真机验证经验。插件入口只转出算法 API，不改 actor/observer/ROS 执行链。 |
| `src/omi_hil_rl/training/flow_matching.py`、`flow_grpo.py` | `policies/flow_matching/` | Flow 算法及 GRPO 更新函数。该策略线仅标注为仿真验证。 |
| ShapeForge 的 `src/omi_shapeforge/sim/local_flow_{scene,env,pose_env,waypoints}.py` | `src/omi_hil_rl/sim/flow_insertion/` | 三轴 MuJoCo 接触环境、可选角度/waypoint 控制和本地场景构造器已迁入。默认观测 15D、动作 3D。 |
| ShapeForge 的 `scripts/simulation/run_flow_insertion.py`、`run_flow_grpo.py` | `scripts/sim/` | 行为克隆、Q 引导在线微调和 Flow-GRPO 入口已迁入，可在新工程独立启动。历史训练结果仍只作为仿真结果。 |
| ShapeForge `vision_scene.py`、`vision_env.py`、`robot_env.py` 与 OMI `shapeforge_train.py` | `src/omi_hil_rl/sim/insertion/`、`scripts/sim/` 和现有训练入口 | 双目预插接仿真已迁入；使用工程内 URDF/光模块网格，10 帧双相机 RGB，state/tactile 保持 padding，接触关闭。迁移副本已完成一步视觉 SAC 训练与权重重载 smoke。 |
| ShapeForge 接触插入场景、环境、规则教师和评估脚本 | `src/omi_hil_rl/sim/insertion/` 与 `scripts/sim/` | 接触资产挂载、逐物理步接触采样、规则教师、单步 smoke 和三 seed 插入/回撤验证已接入。真实夹持与机器人自碰撞仍未验证。 |
| `attention_insertion/` | `perception/` 与 `task/` 中的数据/动作转换接口 | 保留相机 profile、输入哈希和坐标来源，现场标定不提交 Git。 |
| `ros2/`、`scripts/a_insertion_collect.sh` | `ros2/` 和 `scripts/real/` | 保持 ROS package/message 名、录制字段和真机启动顺序。 |
| 两个来源的 `docs/` | 本仓库 `docs/` 按 real/sim/policies/experiments 分层 | 历史结果保留来源和原始证据链接，不重算、不扩大验证结论。 |
| checkpoints、原始回合、SDK、profile 与标定 | `local/`、`data/`、`models/` 或外部私有存储 | Git 忽略。使用来源清单和 SHA-256 关联代码/权重/数据。 |

Flow Matching 算法源码随 OMI 工作树未提交代码复制进来，并已注册仿真专用插件入口。三轴局部插接环境、场景构造器、Flow Matching/Q 引导训练和 Flow-GRPO 续训入口均已迁入。需要的几何网格保存在 Git 忽略的 `local/sim/flow_insertion/runtime/`。来源状态以 `git status` 与原目录副本为准，提交前单独做来源清点。

当前插件可用 `omi_hil_rl.policies.available_plugins()` 发现，逐个读取 `PolicyPlugin.metadata()` 获取版本和接口声明。`real_robot_validated` 只反映每个插件的来源验证状态，不由插件加载或运行通过自动改变。

## 分阶段整理

1. **确认 OMI 基线。** 当前 `/home/linux/dec_ws/omi_proj` 保留 OMI HEAD 与未提交文件。真机相关文件、profile、权重和本机数据先维持原路径，检查新路径解析。
2. **建立真机运行底座。** 固定 ROS distro/overlay、SDK 类型、配置/profile 恢复方法、只读预检、观测预览、数据录制、离线回放和 StereoTacFormer 影子推理入口。它们沿用已有真机验证链路。
3. **归位 StereoTacFormer 插件。** 从已真机验证的发布包迁入网络、ROS/观测适配、运行保护、私有检查点和 profile，作为插件独立管理。逐项核对检查点哈希、profile、时序配置、离线回放和影子推理结果。真机执行入口先保持原路径。
4. **迁入 ShapeForge 仿真环境。** 已接入 Flow Matching 三轴局部插接环境、其行为克隆/Q 引导/GRPO 入口、OMI SAC 使用的双相机 URDF 预插接环境，以及接触插入环境。生成场景、reset、观测、专家动作、接触和完成插入均通过离线测试；双相机 SAC 完成一步训练与 checkpoint 重载，接触环境完成三 seed 的插入/回撤验证。所有几何放入 Git 忽略的 `local/`。接触资产仍属于等效仿真资产，真实夹持、机器人自碰撞和现场参数需设备到位后单独验收。
5. **归位 Flow Matching + RL。** Flow 网络、GRPO 更新、局部插接环境和训练入口已注册为独立仿真策略插件，清楚标注只有仿真验证。后续整理配对评估、运行文档与实验记录。探索 real adapter 时另建新配置与评估，不改变 StereoTacFormer 已验证路径。
6. **形成同仓的实仿对照。** 为每条运行记录保存策略ID、观测版本、动作类型、模拟场景/真机profile、数据/权重哈希及验证范围。等接口和数据回放分别通过后，再开展跨环境比较。

每阶段只迁一类文件，保留来源副本，运行相应回归后再继续。原始数据、模型、SDK 和标定始终留在 Git 之外。
