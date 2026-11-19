# 真机 RL 实现详解：多模态输入、人工接管与异步学习

本文串联 OMI 真机强化学习的执行、采集、训练和恢复链路，适合实现讨论、项目交接及技术报告取材。对象为天机 Marvin **A 臂（左臂）**，主线为 **SpacePilot 人工接管 + BC6148 热启动 + 异步 Actor/Learner + cached 共享双池**。

核对日期：**2026-10-27**；代码依据：仓库基线 `5843bba`，以及本文直接链接的实现。选定配置为 [spacepilot_bc6148_online_rl.json](../../configs/spacepilot_bc6148_online_rl.json)。现场数字引用各证据的原始日期；最新项目摘要记录的是 10 月 24 日现场快照，本文没有重新连接机器人或验收训练效果。本次工作区没有 `local/`，模型、原始数据和部分截图的历史路径列在素材清单中。

本文提供跨模块说明；修改具体功能时，同步维护对应的[模块页](../README.md)、[接口](../interfaces/README.md)与[操作教程](../../tutorials/spacepilot_bc6148_online_rl.md)。未实施的方案以[设计目录](../design/README.md)为准。

## 阅读导航

- [1. 系统目标与实现范围](#1-系统目标与实现范围)
- [2. 进程与数据流](#2-进程与数据流)
- [3. 配置与版本的来源](#3-配置与版本的来源)
- [4. 多模态观测与时间语义](#4-多模态观测与时间语义)
  - [触觉表征：从传感器数值场到网络张量](#43-触觉表征从传感器数值场到网络张量)
- [5. 策略网络结构](#5-策略网络结构)
- [6. 示范采集与 BC6148 初始化](#6-示范采集与-bc6148-初始化)
- [7. 动作空间与 SpacePilot](#7-动作空间与-spacepilot)
- [8. Actor 回合流程与仲裁](#8-actor-回合流程与仲裁)
- [9. ROS 接收端与物理执行](#9-ros-接收端与物理执行)
- [10. 奖励与训练样本准入](#10-奖励与训练样本准入)
- [11. 原始记录与单帧存储](#11-原始记录与单帧存储)
- [12. cached 共享双池](#12-cached-共享双池)
- [13. SAC 更新的实际实现](#13-sac-更新的实际实现)
- [14. 权重发布与恢复](#14-权重发布与恢复)
- [15. 操作入口与监控](#15-操作入口与监控)
- [16. 已有证据与待验收问题](#16-已有证据与待验收问题)
- [17. 素材清单](#17-素材清单)
- [18. 代码与测试索引](#18-代码与测试索引)
- [19. HIL-SERL 参考论文与实验对照](#19-hil-serl-参考论文与实验对照)

## 1. 系统目标与实现范围

系统先通过人工操作得到与真机命令一致的示范，训练初始 Actor；在线运行时，Actor 根据相机、触觉和末端反馈生成动作，操作者可以接管并标记回合结果。实际被接收端接受的人工或策略命令进入经验记录，独立 Learner 使用这些经验继续更新策略。

| 项目 | 本文主线 |
| --- | --- |
| 机器人 | Marvin A 臂，项目命名为左臂 |
| 输入 | 外部 RGB、腕部 RGB、双指触觉数值场、EEF 位姿、历史与相机 mask |
| 策略动作 | 六维末端增量：三维平移 + 三维旋转向量 |
| 人工输入 | SpacePilot 六轴与按键，由 Actor 统一仲裁 |
| 夹爪 | 独立人工按钮控制，不加入六维策略输出 |
| 初始化 | BC6148 权重与归一化继承；新 Critic、优化器、RL 计数与空经验池 |
| 学习 | 项目自定义 PyTorch SAC v2，共享编码器、双 Critic、人工动作 BC 约束 |
| 数据 | 原始周期审计 + 内容寻址帧库 + SQLite 索引 + RAM 双流采样 |
| 回合 | 选定配置 30 秒，跨重启累计最多开始 300 回合 |
| 验证范围 | 已有真实采集、BC 拟合、在线更新与保存证据；自主成功率仍需独立评估 |

仓库还保留 MuJoCo 七关节到达、旧 bag 代理标签、固定 BC 评估、交替式 RL 等路径。它们具有不同的动作和数据契约。尤其不能用仿真的七维关节动作、SB3 训练结果或仿真 GIF 说明这条真机六维链路的效果。

## 2. 进程与数据流

```mermaid
flowchart LR
    S[相机与双指触觉采集] --> O[ROS 观测与十帧窗口]
    F[EEF 反馈] --> O
    O --> P[后台策略推理]
    H[SpacePilot 轴与按键] --> A[Actor 仲裁与回合管理]
    P --> A
    A --> M[人工动作 topic]
    A --> Q[策略动作 topic]
    M --> R[delta_ctrl_node]
    Q --> R
    R --> SDK[IK 与厂商 SDK]
    SDK --> ROBOT[Marvin A 臂]
    ROBOT --> F
    R --> ACK[接受状态与回执]
    O --> D[原始审计与帧库]
    A --> D
    ACK --> D
    D --> C[校验与 SQLite 登记]
    C --> B[Demo / RL 共享 RAM 数据]
    B --> L[独立 Learner]
    L --> W[learner.pt 与 actor.pt]
    W --> P
```

图中的权重箭头在回合外生效，当前回合内 Actor 固定使用一个版本。经验交接通过磁盘文件和索引完成，Learner 不直接调用机器人 SDK。

| 组件 | 所有权与职责 | 主要实现 |
| --- | --- | --- |
| 独立采集进程 | 传感器接入、数值字段和图像发布 | [omi_sensors](../../ros2/omi_sensors) |
| Actor 主进程 | 输入、回合、仲裁、最终 ROS 命令、Learner 子进程管理 | [async_training.py](../../src/omi_hil_rl/hil/async_training.py) |
| 推理线程 | 接受观测快照，产生六维候选；不读取按键或发布动作 | [policy_pipeline.py](../../src/omi_hil_rl/hil/policy_pipeline.py) |
| 审计线程 | 观测、命令、回执落盘，生成可训练片段 | [periodic_control.py](../../src/omi_hil_rl/hil/periodic_control.py) |
| Learner 子进程 | 经验导入、采样、梯度更新、权重发布 | [learner.py](../../src/omi_hil_rl/hil/learner.py) |
| 缓存后台线程 | 校验来源、登记 SQLite、加载与刷新驻留数据 | [cached_replay.py](../../src/omi_hil_rl/training/cached_replay.py) |
| ROS 接收端 | 输入路由、速度保持、IK、SDK 提交、反馈 | [delta_ctrl_node.py](../../ros2/arm_delta_cmd/arm_delta_cmd/delta_ctrl_node.py) |
| 网页与 RViz V2 | 只读观察训练状态和现场数据 | [可视化模块](visualization.md) |

同一个 run 的 Actor 和 Learner 分别通过 `flock` 获取所有权锁。Actor 还检查最终动作 topic 的发布者，避免与另一个人工控制入口同时发布。这些检查不替代现场对其他控制源的核对。

## 3. 配置与版本的来源

### 3.1 四层配置

1. **CLI 默认值**：由各入口的参数定义决定。例如 `HILConfig` 默认回合 15 秒，人工输入通用默认仍为 gamepad。
2. **显式 JSON 设置**：主 JSON 的 `prepare`、`online`、`environment` 分别配置初始化、在线过程和 ROS 环境。
3. **单次运行覆盖**：CLI 优先于 JSON；`--parameter` 和 `--settings` 等价。
4. **会话和模型契约**：已有 run 的 `config.json`、`recipe.json`、checkpoint 和 replay manifest 限定可兼容的输入、动作与训练设置。不能通过改 CLI 静默重解释旧数据。

真机输出与策略启用分别要求命令行显式给出 `--execute`、`--enable-policy`。具体合并和校验由 [run_settings.py](../../src/omi_hil_rl/hil/run_settings.py) 实现，运行快照保存在 `settings_prepare.json`、`settings_online.json`。

### 3.2 选定 JSON 参数

| 参数 | 显式值 | 实际意义 |
| --- | --- | --- |
| `weights_only` | `true` | 继承 BC Actor 与归一化，不导入旧示范 |
| `replay_backend` | `cached` | 全量来源留盘，SQLite 索引，RAM 工作集 |
| `cache_target_gib / cache_limit_gib` | `16 / 20` | 驻留目标 / 受管数据管线预算，非总 RSS 或显存限制 |
| `episode_seconds / max_total_episodes` | `30 / 300` | 单回合时限 / 跨重启累计开始次数 |
| `batch_size` | `64` | 正常 SAC 批次 Demo、RL 各 32 次抽样 |
| `min_online / min_demo` | `100 / 100` | 两流正常训练的驻留门槛；预热例外见第 13 节 |
| `critic_warmup_updates` | `1000` | 前 1000 次只训练 Critic 头 |
| `critic_actor_ratio` | `2` | 预热后每两次 Critic 更新安排一次 Actor 更新 |
| `critic_learning_rate` | `3e-4` | Critic 头学习率；温度优化器也使用此学习率 |
| `actor_learning_rate` | `1e-5` | Actor 输出头学习率 |
| `encoder_learning_rate` | `1e-5` | 选定可训练编码器参数的学习率 |
| `train_tactile_encoder / train_fusion_layer` | `true / false` | 预热后训练触觉 CNN，融合层继续冻结 |
| `bc_weight` | `10` | 人工动作监督项系数 |
| `discount / target_tau` | `0.98 / 0.005` | 折扣 / target 软更新系数 |
| `image_augmentation` | `true` | 图像平移裁剪增强 |
| `max_updates_per_transition` | `1` | 累计 Critic 更新额度按登记 online 条数增长 |
| `publish_every / reload_every_episodes` | `50 / 10` | 每 50 次更新发布；每新增 10 个有效完成回合检查加载 |
| `arbitration_mode` | `after-inference` | 每次推理完成后按最新人工输入仲裁 |
| `exploration_noise_std / clip` | `0.05 / 0.15` | 策略归一化动作上的高斯噪声及裁剪幅度 |
| `input_device / speed_profile` | `spacepilot / standalone` | 人工输入与速度映射方案 |
| `translation_scale / rotation_scale` | `1.5 / 0.3` | 人工名义合速度上限 15 mm/s、3°/s |
| `rgb_max_age_ms` | `500` | latest 路径中的时序诊断参数，不能等同有效硬门控 |
| `no_gripper / no_tag_follow` | `false / true` | 开启人工夹爪，关闭 Marker 跟随 |
| Actor / Learner device | `cuda / cuda` | 独立进程，共用 GPU 时仍存在资源竞争 |
| ROS 环境 | domain `13`，`SUBNET`，非 localhost-only | 跨进程及跨主机发现配置 |

JSON 中还保留 `capacity=4000`、`intervention_capacity=2000`。这两个参数用于 disk 后端容量及会话记录；当前 cached 后端的驻留规模由字节预算和单条数据大小决定，不能将其解读为当前磁盘最多只留 4000 条经验。

### 3.3 任务目录与版本计数

| 对象 | 路径 | 用途 |
| --- | --- | --- |
| 原始 BC6148 | `local/rl_training/spacepilot_bc_20261017_213359_2000_4000` | 新任务的 Actor 初始化来源 |
| 主 JSON 默认 run | `local/rl_training/spacepilot_bc6148_rl_legacy_30s_300_20261017` | 10 月 24 日清理过旧图经验的旧任务 |
| 10 月 24 日后续新 run | `local/rl_training/spacepilot_bc6148_rl_20261024_215949` | 从 BC6148、空池、RL 计数 0 新建的任务 |

**BC6148 的版本号和新 RL 的更新计数属于不同阶段。** 新建时 `bc_version=6148`、`rl_version=0`；后来的 RL6150 表示该 RL 会话的 Critic 更新版本，不能理解为 BC6148 后仅训练两步。已有 run 的实际状态以其文件和进程核查为准，不能由目录名或旧快照推断。

## 4. 多模态观测与时间语义

### 4.1 输入字段与 ROS 来源

观测顶层契约为 `hil-nojoint-current9stack-v1-ros`。下表 shape 不含 batch 维，十槽按旧到新排列。

| 字段 | shape / dtype | 来源与含义 |
| --- | --- | --- |
| `rgb` | `(10,3,128,128)` / `uint8` | 外部相机固定 ROI |
| `wrist_rgb` | `(10,3,128,128)` / `uint8` | 腕部相机已裁剪 ROI |
| `tactile` | `(10,10,16,24)` / `float32` | A/B 两指，各 deformation dx/dy、shear dx/dy、depth |
| `state` | `(10,14)` / `float32` | 前 7 维关节占位，后 7 维 EEF xyz + 四元数 xyzw |
| `camera_mask` | `(10,2)` / `float32` | 外部、腕部图像的可用性 |
| `history_mask` | `(10,)` / `uint8` | 每个历史槽是否实际存在 |

| ROS topic | 消息 / 用途 |
| --- | --- |
| `/camera/camera/color/image_raw` | `sensor_msgs/Image`，外部 RGB 原图 |
| `/omi/wrist/color/image_roi` | `sensor_msgs/Image`，128×128 腕部 ROI |
| `/omi/tactile_grid24x16/a/{deformation,shear,depth}` | 浮点数值网格，A 指 |
| `/omi/tactile_grid24x16/b/{deformation,shear,depth}` | 浮点数值网格，B 指 |
| `/tj/info/eef_left` | `geometry_msgs/PoseStamped`，EEF 位姿 |

`GridProfile` 兼容的基础结构包含关节字段，但在线 `StackObservations` 主动移除关节订阅并生成零占位。当前无关节模型不会将这七个零解释为测得关节角。来源代码：[eef_bc_grid.py](../../src/omi_hil_rl/training/eef_bc_grid.py)、[stack_shadow.py](../../src/omi_hil_rl/training/stack_shadow.py)、[config.py](../../src/omi_hil_rl/hil/config.py)。

### 4.2 相机预处理

外部 ROI 的中心比例为 `(0.507, 0.426)`，短边比例 `0.40`；腕部 ROI 的中心比例为 `(0.500, 0.704)`，短边比例 `0.36`。外部原图按数据 profile 裁剪为 128×128；腕部 topic 已经输出 ROI，策略侧只按图像编码解码为 RGB，不再裁剪一次。插值和边界细节以保存的 `base_contract` 与预处理代码为准，不能用 RViz 显示插值代替训练预处理。见 [ROI 接口](../interfaces/camera-roi.md)。

### 4.3 触觉表征：从传感器数值场到网络张量

**当前真机策略使用双指触觉的空间数值场，并在时间上保留十个观测槽。** 一个时刻，两指各提供五通道、高 16、宽 24 的数据；一个决策窗口为 `(时间10, 通道10, 高16, 宽24)`。这两个“10”分别表示历史长度与双指通道数。

#### 4.3.1 原始图、形变、剪切、深度与 wrench

| 表示 | 数据含义 | 当前基础策略是否直接使用 | 解释边界 |
| --- | --- | --- | --- |
| `raw` 原始触觉图 | 传感器提供的纹理图像，可辅助检查接触、基准和成像 | 否 | raw 是 SDK 的输出命名，不承诺完全没有厂商内部处理 |
| `infer` | SDK 推理/处理相关图像输出 | 否 | 不是 deformation/shear 数值场的替代物；当前 grid 采集不发布此图 |
| `deformation` 形变场 | 相对基准的二维纹理位移，每个空间位置保留 `dx,dy` | 是，每指两通道 | 位移方向和幅值不自动等于力方向和牛顿值 |
| `shear` 剪切相关场 | 形变派生的剪切、旋转或滑移相关二维量，每个位置两个分量 | 是，每指两通道 | 不能仅凭名称当作已标定切向力或确定的滑移标签 |
| `depth` 深度场 | 深度/法向形变相关的空间标量分布 | 是，每指一通道 | 单位和零点依赖 SDK 与基准，不能直接称为毫米、压力或法向力 |
| `wrench` | 每指整体 `Fx,Fy,Fz,Tx,Ty,Tz` 六维估计 | 基础十通道契约不包含 | 空间分布与整体六维量不同；物理单位、源时间与标定需另行确认 |
| 箭头图/深度伪彩图 | 将以上数值绘制成供人观察的 RGB 图 | 否 | 颜色、箭头长度和饱和属于显示规则，不参与策略数值预处理 |

语义依据为[领域术语](../../CONTEXT.md)及采集实现。实时路径通过 SDK 的 `getDeformation2D()`、`getShear()`、`getDepth()` 读取数值；仓库不在 Actor 中从 raw 重新估计这些场，也未在本次工作区审阅厂商内部算法。旧 raw 离线重建是独立来源，不能自动替换实时 SDK 输出。

这种表征显式保留了**接触分布的空间位置、局部向量的方向/符号、不同场的相对幅值以及随时间的变化**。它给模型学习接触、偏载、局部变化等行为相关模式提供了输入条件；是否真正识别滑移或改善策略，应由数据和独立评估证明，不能仅凭使用了 shear 就宣称已实现滑移检测。

#### 4.3.2 完整数值场如何变成 24×16 网格

```mermaid
flowchart LR
    SDK[每指 SDK 数值输出] --> FULL[形变与剪切 288×384×2 深度 288×384]
    FULL --> AVG[每 18 行×16 列做区域平均]
    AVG --> GRID[形变与剪切 16×24×2 深度 16×24]
    GRID --> ROS[ROS 浮点 Image 消息]
    ROS --> JOIN[A 后 B 按固定次序拼为 10 通道]
    JOIN --> HIST[十个观测槽 10×10×16×24]
    HIST --> NORM[checkpoint 固定逐通道归一化]
    NORM --> CNN[逐时刻 CNN 96 维 十槽展开 960 维]
    GRID --> VIEW[独立绘制箭头与深度图 供人查看]
```

实现位于 [tactile_grid.py](../../ros2/omi_sensors/omi_sensors/tactile_grid.py) 的 `block_mean()`。`grid24x16` 按**宽×高**命名，NumPy 数组按**高×宽×通道**存储：

```text
G[row,col,c] = mean(F[18*row:18*(row+1), 16*col:16*(col+1), c])
row = 0..15，col = 0..23
```

向量场分别平均两个有符号分量；depth 用同样的空间分块平均标量。操作保持 `float32`，没有把向量长度除以缩小倍数、转换成 RGB 或量化为 8 bit。下采样后的数值尺度仍沿用 SDK 场的尺度，`vector_scale=1`。

每个格点表示一个 `18×16=288` 个源位置的区域统计，不是单个物理触觉单元。反向向量可能在平均时抵消，局部小接触和高频变化可能被弱化，该过程不可逆。例如同一区域中相等的正负位移平均后接近零，不能据此推断区域完全没有形变。网络输入既不是稠密完整场，也不是区域内向量模长的平均值。

每指 deformation/shear 各 `16×24×2×4=3072` 字节，depth 为 `1536` 字节；双指一组总计 `15360` 字节。在各字段都达到 30 Hz 的理想条件下，净数值载荷为 `460800` 字节/秒，未计 ROS/DDS、元数据和可选 raw/wrench。该降采样发生在采集主机 SDK 之后，降低的是后续发布载荷，不减少传感器到 SDK 的原始流量。

#### 4.3.3 传输、通道顺序与坐标

虽然使用 `sensor_msgs/Image` 容器，数值编码为 deformation/shear 的 `32FC2`、depth 的 `32FC1`。策略解码检查 shape、浮点 dtype 和有限性，再把 `(H,W,C)` 转为 `(C,H,W)`；已经是 16×24 的场不做第二次 pooling。具体拼接见 [GridBuffer.at()](../../src/omi_hil_rl/training/eef_bc_grid.py)。

| 通道下标（从 0 开始） | 内容 | 单通道 shape |
| --- | --- | --- |
| 0、1 | A deformation `dx,dy` | 各 `(16,24)` |
| 2、3 | A shear 两个分量 | 各 `(16,24)` |
| 4 | A depth | `(16,24)` |
| 5、6 | B deformation `dx,dy` | 各 `(16,24)` |
| 7、8 | B shear 两个分量 | 各 `(16,24)` |
| 9 | B depth | `(16,24)` |

历史现场确认 A 为右侧夹爪、serial `X26040546`，B 为左侧、`X26040345`，换设备需重新确认。A/B 对应稳定的通道槽；当前代码不会自动将两指镜像到共同接触坐标，也不会把向量场旋转到机器人 base frame。不能因为两指相对安装，就私自交换通道或翻转符号。

数值数组索引为 `field[row,col]=(dx,dy)`；现有绘图约定 `+x` 向图像右、`+y` 向图像下。绘图约定并非传感器到机器人坐标标定。若以后增加翻转/旋转增强或换传感器安装，须同步处理网格位置、向量分量和符号，并更新输入契约，不能只旋转显示图。

#### 4.3.4 独立采集、时间与缺失

当前 [independent_tactile.py](../../ros2/omi_sensors/omi_sensors/independent_tactile.py) 对每指、每字段独立读 SDK getter 并按该字段自身帧号去重。一指某字段无效，不会阻止其他有效字段发布；同指 getter 仍串行调用，异常隔离不意味着永久阻塞也被隔离。

因此一个策略槽中拼接的 A/B deformation、shear、depth 可能来自各自最近一次读取，不能宣称来自同一曝光或同一设备帧。100 ms 十槽窗口表示 Actor 的参考时间格点，不能理解为十组经过硬同步的触觉采样。

采集端 metadata 记录 `field`、`side`、`sdk_frame_id`、读取开始/结束时间、字段计数和 SDK 哈希；`header_ns` 使用主机读取完成时间，`source_timestamp_ns=null`、`freshness_verified=false` 明示设备源时间未知。基础策略的 `StackObservations` 订阅数值 Image，不把这些独立 metadata/status 当作网络输入，也没有基于它们执行跨字段帧号一致性检查。

| 情况 | 当前主链行为 |
| --- | --- |
| 启动后某个必需触觉场从未收到 | 无法组成当前观测，不以全零代替有效接触数据 |
| 字段 shape 不符或含 NaN/Inf | 拒绝该消息并清除该字段缓存，当前窗口可能不可用 |
| 字段曾正常收到，随后断流 | latest 模式可能继续使用其旧缓存，记录年龄诊断；尚无全面硬拒绝 |
| 历史参考槽尚未建立 | 该槽零填充，`history_mask=0`，整个槽的触觉特征不计算 |
| 只有单指/单字段缺失，希望其他通道继续训练 | 当前没有这种输入契约；基础观测没有逐指或逐触觉字段 mask |

`camera_mask` 只描述相机；`history_mask` 只描述历史槽是否存在。它们不能给出每路触觉的有效性或源新鲜度。这也解释了“采集端能独立发布剩余字段”与“模型支持缺字段推理”是两个不同能力。

#### 4.3.5 归一化与网络中的触觉特征

原始观测、帧库和 replay 保留**降采样后、归一化前**的 float32 数值场。模型前向才使用 checkpoint/recipe 中的 `tactile_mean`、`tactile_std`：

```text
输入 T 的 shape：[batch, time=10, channel=10, height=16, width=24]
mean/std 广播形状：[1, 1, 10, 1, 1]
T_normalized[b,t,c,y,x] = (T[b,t,c,y,x] - mean[c]) / std[c]
```

每个物理通道有自己的均值/标准差，在全部时槽和空间位置共用；A/B 和不同表示不共用一个标量。统计值在初始化 recipe 中确定并随模型保存，BC 全量微调和在线 weights-only 初始化继承原值，在线 replay 增长不会自动重估。仓库从训练数据计算统计的入口使用训练划分，触觉 std 下限为 `1e-4`；实际模型应检查其 recipe 来源，不能擅自用新 batch 的统计替换。代码见 [offline_train.py](../../src/omi_hil_rl/hil/offline_train.py)、[fit_all_bc.py](../../src/omi_hil_rl/hil/fit_all_bc.py)、[networks.py](../../src/omi_hil_rl/hil/networks.py)。

这不是逐帧 min-max 或单位转换。它保留同一固定标度下跨帧的相对幅度，但归一化后的正负表示“高于/低于该通道均值”，不能直接当作物理正负方向。真正的方向应查看归一化前的有符号场及其坐标约定。

触觉 CNN 每个时刻一次性读取**两指拼接的十通道**，第一层卷积就可以混合 A/B 与各场的信息；当前不是左右指各运行一套五通道 CNN。CNN 参数在十个时刻之间共享，每槽输出 96 维，按时序展开为 960 维再与视觉/EEF 融合。时间关系由展开后的融合层学习，没有独立触觉 RNN，也没有显式接触点、滑移分类或力回归辅助损失。具体层结构见第 5 节。

在线预热后可训练的是触觉 CNN 权重，归一化统计仍固定；触觉的训练梯度来自 Critic。原始数值场、标准化数值场、96 维学习特征与整体 wrench 应分别命名，避免把全部内容统称为“力信息”。

#### 4.3.6 表征审阅与可用素材

审阅同一个样本时，建议并列展示 A/B 原始触觉图（如录制存在）、形变箭头、shear 箭头、depth 伪彩色，并列出原始数值 min/max、单位来源、场身份、时间与 mask。截图用于说明，保存的 NPZ 数值用于核验和重建模型输入；缺失 raw 的旧数据不能从十通道网格反推出 raw。

箭头超长标红表示绘图裁剪，不等于力超限；伪彩色饱和不表示底层数值被裁剪。若将触觉图放进报告，应注明字段、A/B 身份、固定显示尺度和来源回合。当前仓库可引用本文新流程图、[数值网格实现](../../ros2/omi_sensors/omi_sensors/tactile_grid.py)、[数值场绘图实现](../../src/omi_hil_rl/real/tactile_vectors.py)及[触觉传输教程](../../tutorials/tactile_grid_transport.md)；真实原始场/截图的 local 路径与补采建议见第 17 节。

### 4.4 十帧窗口如何产生

`RosTransport._pump()` 按接收端 ROS 时钟推进名义 100 ms 参考格点；每次取当前可用输入生成一个状态快照。十槽覆盖 `t-900 ms` 至 `t`。丢失的历史格点用零槽和 mask 表示，不按最近十条动作倒推历史，也不为卡顿补造中间帧。

Start 会保留已经收到的真实历史。回合外手动复位期间的观测可以成为开场上下文，但复位命令本身不作为回合训练动作。当前槽必须存在；latest 路径允许部分历史，由 `history_mask` 告知网络。

这里的 10 Hz 是观测格点与名义动作契约。推理耗时、调度和通信会影响实际命令间隔；当前 after-inference 路径在推理完成后发送，不能从配置推断每 100 ms 必定发出一条命令。

### 4.5 新鲜度的实际边界

在线 periodic 路径显式启用 `latest_mode=True`，并使用 `timing_policy=diagnostic_only_v1`：

- 缺失必需字段、非法 shape、非有限数值等仍会阻止有效输入构造。
- latest 取缓存最新值，不全面执行旧 strict 路径的接收年龄和 header 年龄拒绝规则。
- `source_receive_age_ms`、源 header 和 `timing_warnings` 保留为诊断信息。
- 新的窗口 reference 时间不代表每路传感器产生了新数据；缓存旧 RGB 仍可能得到 `camera_mask=1`。

10 月 24 日已有旧 RGB 被重复使用并入池的实证。因此 `rgb_max_age_ms=500`、图像存在、mask=1、看板有画面都不能单独证明训练输入新鲜。源 header 年龄还包含跨机时钟偏差；本机接收年龄只反映收到消息后经过多久，二者均不等于曝光到决策总时延。

相关代码为 `StackObservations.window()`、`GridBuffer.at(..., latest=True)`；修复要求见[系统健康与新鲜度设计](../design/system-health-monitoring.md)。

## 5. 策略网络结构

### 5.1 编码器

```mermaid
flowchart TB
    E[外部十帧 RGB] --> EC[当前 RGB 三通道]
    E --> EH[过去九帧拼接 27 通道]
    W[腕部十帧 RGB] --> WC[当前 RGB 三通道]
    W --> WH[过去九帧拼接 27 通道]
    EC --> V[共享 ResNet-10 骨干]
    WC --> V
    EH --> HS[共享历史首层 27 到 64]
    WH --> HS
    HS --> V
    V --> VP[四个独立视觉投影 共 1024 维]
    T[十帧双指触觉] --> TC[逐时刻共享 CNN 共 960 维]
    S[十帧状态与 mask] --> SC[状态 150 + 历史 10 + 相机 20]
    VP --> F[拼接 2164 维 再融合为 128 维]
    TC --> F
    SC --> F
    F --> A[Actor 头 输出均值与 log_std]
    F --> Q[双 Critic 头 同时输入六维动作]
```

图中共享指参数共享；四个视觉分支分别计算，当前 RGB 与过去九帧保持独立语义。实现见 [CurrentStackPolicy](../../src/omi_hil_rl/training/eef_bc_stack.py) 和 [Encoder](../../src/omi_hil_rl/hil/networks.py)。

| 分支 | 结构与输出 |
| --- | --- |
| 视觉骨干 | SERL ResNet-10 的 PyTorch 实现，GroupNorm；四个 residual block 通道 64、128、256、512；输出 `(512,4,4)` |
| 当前图像 | 3 通道输入共享骨干；RGB/255 后使用 ImageNet mean/std |
| 历史图像 | 过去九帧按时序拼为 27 通道，经 `Conv2d(27,64,7,stride=2,padding=3)` 接共享骨干后段 |
| 历史首层初始化 | 原 RGB kernel 重复九次并除以 9；此为预训练初始化规则，在线 RL 使用继承的 BC 权重 |
| 视觉投影 | 每路 current/history 各一个：`1×1 Conv 512→16 → Flatten → LayerNorm(256) → Tanh`；共四个 256 维向量 |
| 触觉 | `Conv 10→16,3×3 → ReLU → Conv 16→16,3×3,stride2 → ReLU → AvgPool2d(4) → Flatten` |
| 触觉输出 | 每槽 `(16,2,3)`，即 96 维；十槽展开为 960 维 |
| 状态 | 每槽原 14 维中的关节七维强制归零，再增加一个恒零 joint mask，形成 15 维；十槽 150 维 |
| 融合输入 | `4×256 + 10×96 + 10×15 + 10 + 20 = 2164` |
| RL 融合输出 | `Linear(2164,128) → ReLU`，复用原 stack 网络的首个融合层 |

当前模型没有 GRU 或 attention。不能将原独立 stack 回归模型的 `128→64→6` 末端头写成真机 SAC Actor 头：HIL `Encoder` 截取 128 维融合特征，再接自己的 Actor/Critic。

触觉和状态按 checkpoint 保存的训练统计归一化。无效历史槽在归一化后置零；缺失相机分支由 mask 屏蔽，避免投影偏置把缺失黑图当有效特征。HIL 编码器保持 `eval()`，关闭腕部训练 dropout；这不阻止被选中的参数接受梯度。

### 5.2 Actor 与双 Critic

共享头构造函数 `serl_head()` 为：

```text
Linear(input,256) → LayerNorm(eps=1e-6) → Tanh
→ Linear(256,256) → Linear(256,output)
```

这是当前代码的精确层序，第二个 256 维线性层之后没有额外激活。

- Actor 输入 128 维，输出 12 维，拆为六维 `mean` 和六维 `log_std`。
- `log_std` 限制在 `log(1e-5)` 至 `log(5)`；随机训练动作通过高斯重参数化采样后 `tanh`。
- 两个 Critic 分别输入 `128+6=134` 维，各输出标量 Q。
- target 是 Critic 的独立深拷贝，包含 target 编码器，参数不直接参与梯度更新。

Actor 与在线 Critic 使用同一个编码器对象；Actor 优化器只拥有 Actor 头。可训练触觉参数由 Critic 优化器拥有，Actor 更新时 detach 编码器，避免重复优化共享参数。

### 5.3 冻结与解冻

| 部分 | BC 初始化后前 1000 次 Critic 更新 | 预热之后 |
| --- | --- | --- |
| 视觉骨干、历史首层、四个视觉投影 | 冻结 | 冻结 |
| 触觉 CNN | 冻结 | 由 Critic loss 更新，lr `1e-5` |
| 128 维融合层 | 冻结 | 冻结 |
| Critic 头 | 更新 | 更新 |
| Actor 头 | 不更新 | 每两次 Critic 更新一次 |
| 温度 | 不更新 | 随 Actor 更新 |
| target | 每次 Critic 更新后软更新 | 同左 |
| 固定 BC 参考模型 | 固定 | 固定，仅用于漂移诊断 |

触觉解冻后即使 Actor 头暂未更新，输入特征也可能因共享触觉编码器变化而改变。冻结视觉和融合层不等于整个 Actor 输出保持不变。

## 6. 示范采集与 BC6148 初始化

### 6.1 示范标签

主线监督标签是 `accepted_command`：经过仲裁、转换并被接收端接受的命令增量。它与反馈 EEF 的实际位移分开记录。控制器动力学、跟踪误差和速度保持会使“发了多少”与“实际动了多少”不同。

纯人工采集时按住 Menu 输出人工运动，松开后输出人工零动作。成功、正常超时和普通结束的数据可按连续性规则用于 BC；断连等异常回合排除。数据准备按**原始回合**划分训练/验证，同一原始回合的多个片段不能分到两边，归一化只统计训练数据。

代码入口：[prepare_periodic_bc.py](../../src/omi_hil_rl/hil/prepare_periodic_bc.py)、[behavior_cloning.py](../../src/omi_hil_rl/hil/behavior_cloning.py)、[fit_all_bc.py](../../src/omi_hil_rl/hil/fit_all_bc.py)。读取阶段核验 manifest、样本哈希、连续性和人工来源；BC 优化确定性 `tanh(mean)` 与归一化人工命令的 MSE，并不校准策略探索方差。

### 6.2 BC6148 的来源与结果

来源：`local/rl_episodes/spacepilot_response_20261017_213359`。10 个原始回合中，3 个成功、6 个超时、1 个断连；保留 9 个正常回合，导出 41 个连续片段、1499 个样本。

| 阶段 | 数据与训练 |
| --- | --- |
| 初始训练/验证 | 7 回合 1174 样本训练，2 回合 325 样本留出，选择初始版本 148 |
| 全量粗训 | 从 148 出发，全部 1499 样本，2000 步，lr `1e-4` |
| 全量微调 | 从粗训最佳权重重建 Adam，4000 步，lr `1e-5`，得到 BC6148 |
| 最终拟合结果 | 训练 MSE 约 `0.00223588035`；证据记录重载预测最大差 0 |

最终全量拟合已使用全部正常数据，没有独立最终测试集。该 MSE 是归一化命令误差，不能换称机械臂定位精度或自主成功率。来源证据见 [10 月 17 日快照](../evidence/spacepilot_bc_rl_20261017/README.md)。

### 6.3 weights-only 新建 RL

[prepare_bc_rl.py](../../src/omi_hil_rl/hil/prepare_bc_rl.py) 执行以下步骤：

1. 目标 run 必须不存在，源 checkpoint 必须标明 `training_method=behavior_cloning`。
2. 核对 BC 的 config、contract、recipe；当前入口允许显式调整新回合时限，保持动作和输入解释一致。
3. 创建新 SAC，完整复制 Actor 张量，包括归一化 buffer，并逐项验证参数相同。
4. 新建 Critic 头、target、温度和优化器；同步 target 编码器，保存固定 BC 参考模型与来源 SHA256。
5. weights-only 不读取历史数据索引，不导入原 1499 条示范；Demo、RL 从空开始。
6. 保存配置、空数据索引、初始化报告、初始 checkpoint，最后写 `async_session.json` 作为准备完成标志。

数值预热可用实时观测，或仅用于前向检查的契约零输入；零输入不会变成经验，也不构成传感器验收。任意 RL checkpoint 另起空池的通用入口尚未实现，不能通过替换 `actor.pt` 冒充此流程。

## 7. 动作空间与 SpacePilot

### 7.1 三种动作表示

| 层级 | 表示 | 单位 |
| --- | --- | --- |
| 网络 / replay | `a∈[-1,1]^6`，逐分量范围 | 归一化 |
| Actor 内部物理动作 | `a * physical_action_scale`，基座系 xyz 与旋转向量 | 米、弧度 |
| ROS 到 SDK wire | 平移换轴，旋转向量转换为 SDK ABC | 毫米、角度 |

`HILConfig.physical_action()`、`normalized_action()` 检查 shape、有限性和范围。旋转向量与 ABC 是不同表示；不能把后三个分量直接从 rad 转为 degree 就当作 SDK ABC。

10 月 17 日 BC 数据审计中，实际保存的每分量 scale 为：

```text
平移：0.001500000013 m，约 1.5 mm
旋转：0.010076663457 rad，约 0.5773503°
```

这是证据中该数据/模型的动作范围，实际运行仍应读取所选 run 的 contract。SpacePilot 人工名义合速度上限为 15 mm/s、3°/s，即 100 ms 内约 1.5 mm、0.3°；它与网络逐分量上界不同。网络三个平移分量同时饱和时，命令向量范数可达约 2.598 mm；后三维旋转向量范数可达约 1°。这些是命令空间的数学上界，不是物理跟踪性能保证。

### 7.2 人工输入映射

设备坐标约定为前 `+X`、左 `+Y`、上 `+Z`。standalone 速度基准为 10 mm/s、10°/s，主配置倍率为 1.5、0.3。主配置 deadzone 为 18，模式 `all`，未启用 dominant-axis。

`SpacePilotHILMapping` 会保持平移/旋转组方向并限制到会话动作范围。新采集可建立较大动作范围；已有模型与 replay 不会因调整人工速度倍率而被原地重缩放。若 standalone 要求超过旧 contract，预检拒绝启动。

| 实体按键 / ID | 逻辑码 | 作用 |
| --- | --- | --- |
| Menu / 0 | 311 | 按住人工接管；在线松开归还策略 |
| 数字 1 / 12 | 315 | 开始回合 |
| ALT / 23 | 308 | 成功并结束 |
| Ctrl / 25 | 307 | 普通结束，非成功 |
| ID26 | 314 | 回合外 home |
| ID28 / ID27 | 304 / 305 | 人工夹爪闭合 / 张开，无需按住 Menu |
| ID8 / ID2 | 65536 / 65537 | 跟随 / 保存关系；当前 Marker 关闭时不执行 |

仓库预设为 [spacepilot_hil_oct17.json](../../configs/spacepilot_hil_oct17.json)，主 JSON 实际指向 `local/spacepilot/hil_buttons.json`，运行时校验 profile 和 SHA256。实体 ID 来自现场确认，不能直接套用另一设备。当前 `review=auto`，夹爪键不承担保留/丢弃审核；数字 3 总开关尚未实现。

输入超过 150 ms 未更新时人工候选归零；断连或 250 ms 轮询停顿触发断连处理。启动、重连时已经按住的键需要先释放再触发。实现：[operator_input.py](../../src/omi_hil_rl/real/operator_input.py)、[spacepilot_control.py](../../src/omi_hil_rl/real/spacepilot_control.py)。

### 7.3 策略探索

在线 Actor 默认推理确定性 `tanh(mean)`，策略被仲裁选中后再加显式噪声：

```text
noise = clip(Normal(0, 0.05), -0.15, 0.15)
selected = clip(mean_action + noise, -1, 1)
```

人工动作不加噪声。审计保存 `mean_action`、`clipped_noise` 和裁剪后实际 `applied_delta`；replay 标签保存最终被接受的动作。该探索来自 [GaussianExploration](../../src/omi_hil_rl/hil/exploration.py) 的独立随机数生成器，与 SAC 更新中的高斯重参数化采样不同。

## 8. Actor 回合流程与仲裁

### 8.1 回合主流程

```mermaid
flowchart TD
    LOAD[校验并加载 Actor 权重] --> WAIT[WAIT_START 等待新开始事件]
    WAIT --> START[Start 保留真实历史 创建原始回合]
    START --> ACTIVE[ACTIVE 更新观测与输入]
    ACTIVE --> END{结束或异常事件}
    END -- 无 --> INF[等待后台推理完成]
    INF --> ARB[按最新 Menu 和轴值仲裁]
    ARB --> CMD[按来源路由命令 记录 ID 与观测快照]
    CMD --> ACTIVE
    END -- 成功或普通结束或超时 --> SAVE[停止输出 捕获边界 完成审计]
    SAVE --> VALID[校验有效区间 导出片段]
    VALID --> CHECK{达到换权重检查间隔}
    CHECK -- 是 --> LOAD
    CHECK -- 否 --> WAIT
    END -- 断连或接收端等异常 --> AUDIT[保留异常审计 不导入该异常回合]
    AUDIT --> PAUSE[暂停自动采集 按错误状态处理]
```

实际还会处理接收端握手、记录线程异常、Learner 退出等条件。开始后每个 source 先通过带 ID 的零命令确认接受协议；握手命令的 gate 不属于训练动作候选。回合结束先停止输出，捕获边界观测，再允许回合外复位，避免把复位运动混进末条 transition。

### 8.2 after-inference 与 immediate

| 模式 | 人工选择时刻 | 调度行为 |
| --- | --- | --- |
| `after-inference`，主配置 | 消费推理结果时读取最新 Menu/轴值 | 按住接管期间仍推理；人工动作可能等待推理完成 |
| `immediate` | 人工接管路径无需等待策略结果 | SpacePilot 首个非零与归零边沿可立即发送，持续运动按 10 Hz 调度 |

after-inference 不会在推理开始时锁定人工状态；若推理期间按下 Menu，完成后选择最新人工输入。来源切换时发送停止，再发送新来源命令。成功、普通结束、断连等事件由主循环处理，不需要等一个正常策略候选才能结束回合。

当前推理流水线只有一个 worker、一个可替换 pending 输入和一个结果槽。忙时 pending 合并为最新观测；完成结果携带真正使用的输入快照，只消费一次。观察驱动模式下，没有新结果表示本轮不发新命令，不会因推理慢自动插入一个训练零动作。接收端的速度保持与断流期限仍按自己的规则运行。

旧 `choose_action()` 路径存在 100 ms 候选年龄门槛；当前 periodic `observation_action()` 使用完成触发和时序诊断，不能把旧路径门槛写成所有在线动作都具备的保证。

### 8.3 命令路由与异常传播

虽然异步主入口复用了 [alternating.py](../../src/omi_hil_rl/hil/alternating.py) 的 `make_transport()`，Learner 在当前主线中仍与 Actor 并行。该工厂创建 `RoutedTransport`：

- 人工动作与回合外复位走接收端配置的 manual topic，默认 `/omi/action/manual_decision`。
- 策略动作走 `/omi/action/decision`。
- 两个发布者都由同一个 Actor 拥有；SpacePilot 不是另一个 ROS 发布进程。
- 每条训练候选使用 `hil:<uuid>` 标识，命令消息的 layout 与 trace 保存 ID。
- 停止时向两路发布无 ID 零命令，停止命令不伪造训练 transition。

主循环不逐条阻塞等待物理执行；回执异步进入审计。已发送命令长期没有确认时有约 1 秒的链路静默检查；收到契约不符或拒绝状态也会报错。审计队列上限 256，满队列时报错，避免静默丢弃录制数据。Learner 异常退出会通过 Actor 健康检查传播，自动采集暂停；外层 PAUSED 分支可保留人工复位/home 等能力，直到关闭会话。

## 9. ROS 接收端与物理执行

### 9.1 坐标、单位与速度保持

Actor 内部物理动作在 SDK 出口执行一次 `(x,y,z)→(x,-z,y)` 换轴，并将旋转向量转换为 ABC。ABC 按 `Rz(C) Ry(B) Rx(A)` 组合，wire 单位为 mm/degree。实现：[sdk_action.py](../../src/omi_hil_rl/real/sdk_action.py)。

接收端把名义每 100 ms 的增量乘以 `manual_command_rate` 或 `policy_command_rate`，形成保持速度；默认 200 Hz 控制周期按速度积分小增量、求 IK、限制关节目标步进并下发。名义命令周期与实际消息间隔是两个量，`delta_splits` 只作为兼容参数保留。

运行中 IK 以最近命令目标为锚点，不是每次从最新反馈重新起算；调度延迟不通过积压补发一个大步来追赶。反馈 EEF、最近命令目标、输入旋转向量和 SDK ABC 应分别观察。

| 接收端代码默认 | 值 |
| --- | --- |
| `ctrl_rate` | 200 Hz |
| `manual_command_rate / policy_command_rate` | 10 / 10 Hz |
| `manual_timeout / delta_timeout` | 0.25 / 0.25 s |
| `max_step_deg` | 每控制周期关节目标最大步进 2° |
| `start_mode` | 3，关节阻抗 |
| `eef_publish_rate` | 50 Hz |
| `connect_on_start / motion_authorized` | `false / false` |
| TCP 球形包络半径 | 100 mm |

这些是接收端代码默认，不代表某次现场参数，也不是停止距离或安全验收指标。连接需要显式授权参数；工具参数在切模式前通过 clear/set/send 设置并检查返回值。反馈关节角由度转弧度，EEF 由反馈 FK 再左乘安装矩阵。A 臂安装矩阵使用平移 `(0,0.0260,1.121)m` 与 `Rx(-90°)`，不自动从任意外部 TF 读取标定。

### 9.2 回执与停止的含义

`queue_accepted` 表示接受命令，`velocity_zero_stopped` 表示零速度停止处理；`velocity_window_sent` 表示观察窗口结束，可能同时有 `velocity_hold_continues=true`。记录中的 `execution_confirmed=false` 明确保留物理到达未知。

普通零动作会清速度和 `have_goal`、停止新增目标，但不会用当前反馈替换最后 SDK 目标；机械臂仍可能追踪最后目标。无 ID 零命令只取消自身通道，带 HIL ID 的零动作可以作为正式来源接管。软件断流停止不能等同物理急停。

现有运行路径仍有 `clear_set` 失败后继续设置目标、未检查 `send_cmd` 返回值便推进本地目标的缺口。启动时工具初始化的返回值检查不能覆盖此问题。触觉保护默认关闭；开启时主要约束策略通道，人工通道不受这项触觉拦截，具体撤退与健康条件见[触觉保护教程](../../tutorials/tactile_guard.md)。

10 月 17 日特定 200 Hz/模式 3 记录中，全零后约 0.22–0.30 秒近停、X 拖尾约 0.44–0.92 mm。原始条件、阈值和平滑窗口见[控制响应证据](../evidence/control_response_20261017/README.md)，不能推广为所有姿态、负载和输入下的保证。

## 10. 奖励与训练样本准入

### 10.1 transition 的含义

一条训练记录包含 `(observation, executed_action, reward, next_observation, terminated, truncated)`，同时保存来源、时间、命令 ID、回执与策略版本。字段虽然名为 `executed_action`，当前契约明确表示**被接受的命令**，不是由反馈反推的实际位移。

| 结束情况 | 末条奖励 | `terminated` | `truncated` | bootstrap |
| --- | --- | --- | --- | --- |
| 人工成功标记，且最终 transition 合格 | 1 | true | false | 关闭 |
| 正常超时 | 0 | false | true | 保留 |
| 普通结束 | 0 | false | true | 保留 |
| 中间数据断点形成的有效片段末端 | 0 | false | true | 保留 |
| 输入断连、接收端异常等异常回合 | 不生成该异常回合的训练数据 | — | — | — |

非末条正常步骤奖励为 0。奖励契约是 `human-success-0-1-timeout-bootstrap-v1`，没有额外距离奖励、接触奖励、动作惩罚或自动视觉成功分类器。

成功必须落在原始回合最后一个合格 transition 上。如果最终区间不合格，不会将成功奖励随意移到更早片段；因此“人工标记成功回合数”和“正奖励条数”需要分别统计。超时截断保留 bootstrap，采样给 SAC 的 `dones` 按真正 terminated 处理。

### 10.2 从周期审计生成片段

[periodic_replay.py](../../src/omi_hil_rl/hil/periodic_replay.py) 的 `eligibility()` 和 `convert()` 核查：

1. 当前与后继观测存在，外部定位/跟随的控制 epoch 一致。
2. gate 为真实 `human` 或 `policy` 候选，而非握手或无候选零命令。
3. 同一 command ID 有 `queue_accepted` 或 `velocity_zero_stopped` 接受证据。
4. 回执的 A 臂、base frame、`velocity_hold`、动作来源、wire 数值和名义 0.1 秒契约一致。
5. 观测字段、shape、dtype、有限值、无关节占位、当前相机可用性和动作范围符合 contract。
6. 由归一化动作重新换算得到的 wire 与实际记录相符。

不合格区间保留审计并切断连续片段；正常结束回合的合格前后区间可分别导出。异常结束回合整体不按正常经历导入。`pairing.json` 的诊断配对计数与真正准入逻辑有不同职责，不能单凭 `invalid_pairs` 推断全部样本无效。

时序仅诊断模式放宽了旧 strict 路径的观测到发送、接受回执延迟与 EEF 因果配对门槛，保存实际间隔和诊断项。对于标记了 `manual_timing` 的 SpacePilot 即时边沿路径，仍额外要求观测递增、实际命令区间 80–150 ms、无中途外部停止；快速启停和复用观测只进入审计，不伪造 100 ms 训练步。该约束不能代替相机新鲜度门控。

### 10.3 成功标签与自主效果

允许人工接管的成功回合，可能大部分动作都来自人工；最后一步来源为 policy 也不能证明整回合自主完成。报告自主效果时，应单独记录固定权重、任务初态、允许的人工操作、全过程接管次数/时长以及成功判据。BC MSE、Critic loss、Q 均值和人工成功标记均不能单独给出自主成功率。

## 11. 原始记录与单帧存储

### 11.1 一个 run 的主要文件

以下为典型结构，部分文件按运行阶段生成：

```text
run/
├── config.json                    HIL 观测、动作和回合契约
├── recipe.json                    编码器、归一化及来源约定
├── dataset.json                   初始化数据策略与来源索引
├── bc_initialization.json         BC 继承校验及新 RL 初始化报告
├── async_session.json             初始化完成的会话定义
├── settings_prepare.json          初始化时参数快照
├── settings_online.json           在线启动参数快照
├── actor.pt                       发布给执行端的 Actor
├── learner.pt                     完整 SAC 训练断点
├── async_state.json               Actor 阶段与实际加载版本
├── status.json                    Learner 更新及 replay 状态
├── learner.log                    Learner 子进程日志
├── episode_removals.json           可选：已移除原始回合的预算台账
├── periodic_episodes/<原始回合ID>/
│   ├── staging.json               开始记录
│   ├── observations/<reference>.npz  每个实际观测格点
│   ├── 000000.npz ...             各条命令及实际输入快照引用
│   ├── frames/<sha256>.npz        去重的单帧数值数据
│   ├── receipts.jsonl             接收端回执
│   ├── boundary.npz               回合结束边界观测
│   ├── interruptions.json         中间停止/交接记录
│   ├── pairing.json               命令与观测配对诊断
│   ├── timing_diagnostics.json    时序诊断
│   └── audit.json                 完整回合结果、片段与排除原因
├── episodes/<回合ID-segment-序号>/
│   ├── staging.json
│   ├── 000000.npz ...             合格 transition
│   ├── ready.json                 可供导入
│   └── imported.json              cached 下表示已登记 catalog
├── replay/
│   ├── manifest.json              后端、contract、预算与来源
│   └── catalog.sqlite3            全量来源及样本索引
└── monitor/
    ├── actor.json / learner.json  遥测快照
    └── *.events.jsonl             阶段、导入、发布和退出事件
```

原始回合 ID 与派生片段 ID 不同；一个物理回合可以有多个训练片段。监控快照不是恢复数据的替代物，`ready` 也不证明全部样本已经进入内存。

### 11.2 单帧内容寻址

版本 `omi-observation-frames-v1` 由 [observation_storage.py](../../src/omi_hil_rl/hil/observation_storage.py) 实现。每个单帧按字段名、dtype、shape 和原始数值字节计算 SHA256，存为 `frames/<id>.npz`。十帧窗口保存有序 frame ID 和相对帧库目录，读取时校验并重建数组。

首个窗口保存实际十槽，后续相邻窗口通常共享九槽，减少磁盘重复。当前/后继窗口和原始审计也可引用同一帧库。哈希校验关注数值内容及结构，不是仅比较压缩文件名。

历史缺失槽保留 mask；代码同时支持旧内嵌数组格式，但同字段同时内嵌和引用会拒绝。归档必须保留片段依赖的原始回合帧库，单独拷贝 `episodes/` 的 ready 目录通常不完整。

### 11.3 写入与导入的一致性

审计后台写者先完成数据、回执、边界和导出，再写完整 `audit.json`。JSON 和 checkpoint 使用临时文件、flush/fsync、原子替换及目录同步，读取者不会把半个单文件当成完整发布。

cached 后端扫描完整原始 audit 或 reviewed ready 来源；当原始 audit 已负责某个回合时避免再将对应派生片段重复登记。来源指纹阻止同一 episode ID 被另一个路径或变更后的内容悄悄替换。完整来源校验通过后以 SQLite 事务提交小型索引，数组留在原始文件中。

### 11.4 磁盘去重、缓存共享与模型输入的区别

| 层级 | 保存什么 | 共享/压缩的边界 |
| --- | --- | --- |
| 采集端 grid | 16×24 触觉 float32 数值场 | 空间区域平均有损，不是无损压缩 |
| 原始回合帧库 | 单个历史槽的全部观测字段，包括 RGB、触觉、state 和 mask | 每回合内部按完整槽内容 SHA256 去重，NPZ 压缩；不是逐模态图像去重 |
| 窗口/transition 文件 | 帧库引用、命令、奖励、来源、时间和回执 | 相邻十帧窗口可以引用同一批单帧文件 |
| SQLite catalog | 来源指纹、样本路径、元数据和归属 | 不存整套图像/触觉大数组 |
| RAM replay 工作集 | 已解码的完整 observation 与 next_observation、动作、奖励和终止量 | 同一在线人工 transition 可被两流共享；不同 transition 的重叠历史不按帧再共享 |
| CPU batch / GPU tensor | 从驻留 transition 复制出来的训练批次；GPU 前向时转浮点并归一化 | 这是额外批次/模型开销，不等于磁盘压缩大小 |

帧 SHA256 包含该槽所有数组。外部相机不变，但触觉或 EEF 改变时，仍会得到新的完整槽 ID；不能用“帧 ID 在变化”证明每路传感器都在更新。相同数值在不同原始回合也没有全局帧库去重保证，跨回合复制/迁移必须保留各自引用。

对当前基本契约，按 shape/dtype 直接计算（不含 NPZ 压缩与元数据）：

```text
双相机十槽：2 × 10 × 3 × 128 × 128 × 1 = 983040 字节
双指触觉十槽：10 × 10 × 16 × 24 × 4 = 153600 字节（150 KiB）
状态 + 相机 mask + 历史 mask：560 + 80 + 10 = 650 字节
一个完整 observation：1137290 字节
一个 RAM transition 数值载荷：2 × 1137290 + 6 × 4 + 8 = 2274612 字节
```

这里的最后 8 字节是各一个 float32 的 reward 和 done。`CachedDualReplay` 再按每条加 4096 字节头部预留，当前基本契约下 16 GiB 驻留目标对应 `floor(16×1024³/2278708)=7539` 个底层缓存位置；它不是磁盘经验上限。batch64 的纯数值数组约 138.83 MiB，额外 human batch、预取批次、浮点图像、GPU 激活与优化器仍需单独占用内存。上述数字是代码布局推算，不是本次 RSS/显存实测。

## 12. cached 共享双池

### 12.1 两流成员关系

| 样本类型 | 可进入 Demo 流 | 可进入 RL / online 流 | 当前 weights-only 初始化 |
| --- | --- | --- | --- |
| 显式导入初始人工示范 seed | 是 | 否 | 0 条 |
| 本次在线人工接管 | 是 | 是 | 采集后增加 |
| 本次在线策略动作 | 否 | 是 | 采集后增加 |

在线人工样本只保存一份底层 transition，两个流各持成员索引。因此 `Demo条数 + RL条数` 会重复计算人工交集，不等于独立样本总量。

表中是来源准入关系。实际 RAM 成员由两个流独立挑选，一条人工记录可能暂时仅驻留于 Demo、仅驻留于 RL，或同时在两流中；不会因来源是 human，就强制把所有驻留人工条目同时加入两个采样集合。

正常 SAC batch64 从 Demo 抽 32 次、RL 抽 32 次，各自独立、有放回，之后打乱。人工样本也在 RL 流中，所以这不是人工/策略严格各半；同一人工样本可能在一个 batch 中重复出现或被两流都抽中。额外 BC loss 使用单独的 `sample_human(64)`。

### 12.2 磁盘全量与内存工作集

SQLite 保存全量已登记经验；RAM 只驻留工作集。当前类默认刷新策略是近期部分与随机历史子集结合：`recent_fraction=0.5`、`turnover_fraction=0.1`、`refresh_every=200` 次采样请求，并可由新来源登记触发刷新。这些是后端代码/manifest 的设置，主 JSON 没有逐项显式覆盖。

Demo 与 RL 独立选择/淘汰成员，只有双方都不再需要时才释放共享底层条目。RAM 淘汰不删除磁盘历史。恢复会重新填充工作集，成员选择和随机次序不保证逐位相同；训练抽样也不是对全历史目录直接均匀抽样。

16 GiB 是共享驻留数据目标；20 GiB 覆盖受管驻留数据、加载工作空间、帧读取缓存、批次和元数据预留。模型、CUDA、Python 分配器额外开销和 OS 页缓存不在这个预算内。缓存按字节计算容量，不在启动时强制预分配完整 16 GiB。

两流最低配额在训练前检查，固定 seed 也计入；不能依赖随机成员恰好重合来满足一个本来放不下的配置。batch 分配若超过受管预算会显式报错。

### 12.3 应观察哪些计数

| 字段 / 状态 | 解释 |
| --- | --- |
| `stream_counts` | 当前驻留、可采样的两流成员数 |
| `catalog_online` | 已登记的全量在线经验数，包含人工和策略 |
| catalog seed / intervention 计数 | 来源构成，不能直接与 online 相加为独立总量 |
| `imported.json` 的 `catalog_registered` | 已经进入持久索引，未承诺此刻驻留 |
| `loader_busy` | 缓存加载线程状态，旧快照不能证明当前仍在加载 |
| `training_ready` | 原始回合有可训练 transition，未证明已完成梯度更新 |

实现与操作分别见 [cached_replay.py](../../src/omi_hil_rl/training/cached_replay.py)、[replay_sources.py](../../src/omi_hil_rl/training/replay_sources.py)、[cached 教程](../../tutorials/cached_replay.md)。

### 12.4 一条经验从落盘到训练的完整路径

1. Actor 记录观测、命令和异步回执，正常回合收尾后写完整 audit，导出连续有效片段。
2. Learner 调用 `import_ready()` 发现来源，cached 后端约每秒扫描一次；原始 audit 优先于其派生 ready 片段，避免重复计数。
3. loader 校验完整来源、数值契约与文件哈希，用临时索引行暂存，最后整回合事务登记到 SQLite。相同来源再次扫描不会增加库存。
4. 后台根据两流配额、近期部分和随机历史子集选择驻留 ID；读取其 NPZ/帧引用，重新验证哈希并展开十帧 observation/next_observation。
5. 更新驻留缓存和独立 Demo/RL 成员集合。替换期间尽量保留旧可采样成员，待新成员就绪后发布新集合；不需要两流的条目才被回收。
6. 训练采样在内存中复制数据组成 batch。可选预取由一个 batch worker 完成，普通混合 batch 与 human batch 各维护预取结果；常规采样阶段不逐条从原始磁盘解码。
7. Learner 在模型端归一化并更新参数；达到发布条件后保存 checkpoint。登记、驻留、抽样、更新和发布是五个不同进度。

SQLite 使用 WAL、`synchronous=FULL`，临时表放文件存储；`UNIQUE(source,step)` 与来源指纹辅助去重。replay 自身还有 writer 锁，后台加载错误会传到训练端，避免悄悄跳过已变更或损坏的来源。正常关闭提交数据库、执行 WAL checkpoint、写 manifest 并释放 RAM；重启从持久索引重建工作集。

例如，磁盘登记 10000 条 online，其中 3000 条人工，在无 seed 时逻辑 Demo 来源为这 3000 条；独立经验总数仍为 10000。16 GiB 工作集未必同时容纳这 10000 条展开 transition，RAM 中各流数量应读 `stream_counts`，不能直接复制 catalog 数字。此例仅说明计数关系，不代表某次现场库存。

### 12.5 Demo、RL、BC 与人工接管分别负责什么

**Demo/RL 是经验来源与采样机制，BC/SAC 是使用这些经验的学习目标，人工接管是在线行为选择机制。** 它们不是四套相互独立的机器人控制器。

| 名称 | 在本项目中的含义 | 如何影响策略 |
| --- | --- | --- |
| 离线示范 / seed | 在线开始前已有、显式选择导入的人工 transition | 可以进入 Demo 流；当前 weights-only 配置不导入 |
| 在线人工接管 / intervention | 当前策略运行时，人工在它实际到达的状态下接手操作 | 已接受动作可进入 Demo 与 RL 的候选来源，补充纠错状态和动作 |
| 在线策略经验 | 策略被选中后与真实环境交互得到的 transition | 进入 RL 流，保留成功前过程、正常未成功经历和探索结果 |
| Demo buffer | seed 与在线人工经验构成的示范采样流 | 在正常 SAC batch 中保证一半采样名额，并供附加 BC 项采样 |
| RL buffer | 全部合格在线经验构成的采样流，包括人工和策略 | 让 Critic 接触当前机器人实际访问的状态与动作后果 |
| 离线 BC | 使用人工动作标签的监督拟合 | 产生初始 Actor，例如 BC6148 |
| 在线 BC 附加项 | 在线更新时，让 Actor 在 Demo 观测上拟合已接受人工动作 | 以 `bc_weight=10` 加到 Actor loss 中 |
| SAC | 用奖励和后继观测学习 Q，再据 Q 与熵项改进策略 | 允许优化任务结果，学习不必逐动作复制人工轨迹 |

用集合表示来源资格，设 `D_seed` 为初始示范、`D_human` 为在线人工、`D_policy` 为在线策略：

```text
D_Demo = D_seed ∪ D_human
D_RL   = D_human ∪ D_policy
当前 weights-only：D_seed = 空集
```

这些集合描述全量来源关系，实际 RAM 两流是各自选择的驻留子集。当前旧 1499 条 BC 示范对新任务的影响保存在初始权重与归一化中，它们不会自动重新出现在 Demo buffer；新 Demo 依赖新任务里的人工接管。

**Demo 中的动作不因“来自人工”就获得正奖励。** 来源与结果是两个字段：人工纠错动作通常仍是 reward=0；正常超时回合中的人工动作也可能合格。当前没有根据 Q 值筛选“仅优于策略的人工动作”，没有按成功/失败比例配额采样，也没有按 TD error 实现 prioritized replay。采样偏向来自 Demo/RL 分流和近期工作集策略。

设当前驻留 RL 流的人工比例为 `p`，正常 batch64 的预期人工抽样数为：

```text
Demo 半批：32 次人工抽样
RL 半批：期望 32p 次人工抽样
总计：32 + 32p，占比 0.5 + 0.5p
```

例如 `p=25%` 时，预期人工占比是 62.5%，不是 50%；有放回抽样下每个实际 batch 会波动。Demo 额外 BC batch 还会进一步提供人工监督。这与 Critic/Actor 更新比 2:1、累计更新额度比例 1、回合中人工接管时间占比是四个不同量。

## 13. SAC 更新的实际实现

本节按 [networks.py](../../src/omi_hil_rl/hil/networks.py) 的 `omi-hil-sac-shared-serl-v2` 和 [learner.py](../../src/omi_hil_rl/hil/learner.py) 描述。它采用 RLPD 风格的目标 Q，不能直接替换成带 target 熵项的教科书 SAC 公式。

### 13.1 Critic 目标

记观测为 `o`，被接受的归一化命令为 `a`，真实终止 mask 为 `d`；`Q̄` 为 target Critic。下一动作由当前 Actor 随机采样：

```text
a' ~ πθ(· | o')
y = r + γ (1-d) min(Q̄1(o',a'), Q̄2(o',a'))
LQ = mean over samples and both heads of (Qi(o,a) - y)^2
```

当前 `y` 中没有 `-α log π(a'|o')`。成功末条 `d=1`，所以 target 为 1；超时和普通结束的截断保留 bootstrap。主配置 `γ=0.98`。

### 13.2 Actor 与人工 BC 项

```text
aπ ~ πθ(· | o)
Lactor = mean[α log πθ(aπ|o) - (Q1(o,aπ)+Q2(o,aπ))/2]
         + 10 × MSE(tanh(μθ(o_human)), a_human)
```

Actor loss 使用两个 Q 的**均值**，target 使用两个 Q 的**最小值**，两者不能混写。BC 项对齐单独 Demo batch 的真实人工命令；固定 BC 参考模型用于记录 `bc_reference_mse` 和最大绝对漂移，不是 BC loss 的监督目标。`bc_weight=10` 也不是对固定初始 Actor 的 KL 约束。

Actor 更新时 Critic 参数临时禁用梯度，仍保留 Q 对动作的梯度；Actor 的编码器特征 detach，因此共享触觉权重由 Critic 更新。固定 BC 参考与 target 均无直接梯度更新。

### 13.3 温度、target 与数值处理

温度由 `alpha=softplus(temperature_raw)` 保持为正，初始化约 0.01。当前代码在 Actor 更新时使用：

```text
Lalpha = softplus(temperature_raw) × (-mean(next_log_prob) + 3)
```

其中 `next_log_prob` 来自本次目标计算时对 `o'` 的策略采样，并在无梯度上下文中得到；代码注释使用目标熵 `-6/2`。如需复现实验，应沿用这条实际表达式及其符号约定，不凭另一 SAC 实现替换。

每次 Critic 更新后执行 `target = (1-τ)×target + τ×critic`，`τ=0.005`。优化前检查 loss 有限性，梯度范数裁剪为 5，并拒绝非有限梯度。tanh 高斯 log-prob 使用稳定 Jacobian 修正，包含饱和动作的情况。

图像增强为复制边缘 padding4 后随机裁剪回 128×128。同一样本、同一视角的十帧共用位移，两视角分别取位移；当前与下一观测分别增强。增强不原地修改 replay 数据，触觉和状态不做这项图像操作。

### 13.4 预热、门槛与更新预算

正常 SAC 训练需要驻留 online、Demo 各达到 100。实现还允许 **Demo-only Critic warmup**：共享编码器冻结、更新数小于 1000 且 Demo 达门槛时，可只从 Demo 抽样训练 Critic，不必等待正常混合批次条件。当前空池在线人工样本同时属于两流，实际启动仍要先采集人工经验；只有策略样本而没有 Demo 无法训练。

前 1000 次 Critic 更新不更新 Actor/温度；第 1001 次触觉开始可训练，第 1002 次符合 2:1 调度的 Actor 更新条件。预热阶段版本递增不意味着 Actor 已学习了新行为。

累计额度为：

```text
allowance = critic_warmup_updates
            + floor(catalog_online × max_updates_per_transition)
当前配置：allowance = 1000 + catalog_online
```

该计数限制 Critic 更新总数，不是每次重启重新发放，也不是“每条在线经验只被抽一次”。有放回抽样和 BC 附加 batch 会重复使用数据。额度耗尽进入 `waiting_for_update_budget`，新回合登记后继续；Actor 等待 Start 时 Learner 仍可训练到额度上限。`learner_update_delay=0` 表示没有额外资源节流延迟，不取消额度约束。

### 13.5 训练指标的解释

Learner 保存实际 Critic 批次优化前的 Q、target、TD 误差，以及 `positive_reward_count`、`terminal_count`、`positive_terminal_count`。只有批次包含对应样本时才出现 `positive_q_mean`、`terminal_target_mean`，缺字段不能补成 0。

这些计数是抽样次数，可能重复命中同一正奖励；它们不代表新增成功回合数。观察负 Q 或 loss 波动时，应同时检查稀疏正奖励命中、bootstrap、数据来源、BC 漂移和固定策略评估，不能仅按 loss 更小断言真机效果更好。

### 13.6 人工数据如何同时参与 RL 和 BC

正常 Actor 更新中，相同来源的数据可以以不同方式参与损失：

| 优化项 | 使用 replay 中哪些内容 | 动作的角色 |
| --- | --- | --- |
| Critic TD loss | Demo/RL 混合 batch 的观测、已接受动作、奖励、后继观测和终止量 | 评价曾经实际被接受的动作；人工和策略动作都能训练 Q |
| Actor 的 RL 项 | 混合 batch 的观测，再由当前 Actor 重新采样动作 | 通过 Q 对新候选动作的梯度改进策略，不把 replay 动作当监督标签 |
| Actor 的 BC 项 | 另取 Demo batch 的观测与人工动作 | 将人工动作直接作为 MSE 标签，约束确定性 Actor 输出 |
| 固定 BC 参考漂移 | 当前观测上的 Actor 与固定初始 BC 输出 | 只记录差异，不自动形成额外 loss 或选择最佳权重 |

因此，“把人工数据放进 Demo 池”与“给 Actor 加 BC loss”是可分开的设计。即使不加 BC loss，人工 transition 仍可通过 Q 学习和混合观测分布影响策略；当前实现同时使用两条路径。Critic 预热阶段则只有 TD 学习，暂不更新 Actor。

一个说明性回合可以是：策略执行 3 步 → 人工纠正 2 步 → 策略执行 1 步并标记成功。假定全部区间通过准入，则 RL 来源增加 6 条、Demo 来源增加其中 2 条；仅最后一步 reward=1，前五步为 0。两个人工步骤可以通过 BC loss 提供直接动作监督，也可以通过 TD loss 学习其后果。这个回合仍属于有接管成功，不是自主成功。

稀疏奖励的影响通过多轮 bootstrap 向先前状态传播。当前 target 在后继观测上重新采样当前策略动作，**并非直接把记录中下一步人工动作的 Q 当 target**；也不在文件中把整条成功轨迹的每步奖励改成 1。在理想、单次终止奖励且无其他奖励的简化轨迹里，离成功越远的折扣回报约为 `γ^k`；实际 Q 还受函数逼近、采样分布和策略变化影响。

BC 初始化给出已有行为，Demo 采样提高人工状态的训练频率，在线纠正补充策略偏离后的经验，RL 则利用后果与奖励优化行为。能否超越初始 BC，需要无接管固定策略评估；调小 BC 误差本身不能回答这个问题。原版 HIL-SERL 对人工数据的用法与我们的差异见第 19 节。

## 14. 权重发布与恢复

### 14.1 发布和加载不是同一个事件

Learner 启动时发布初始状态，此后默认每 50 次 Critic 更新发布，并在正常停止时保存。`publish()` 先原子写 `learner.pt`，再原子写 `actor.pt`；每个文件完整，但两文件并非同一个跨文件原子事务。异常中断后需核对版本和内容，不能仅凭两个文件都存在认定一致。

Actor 每新增 10 个有效完成回合，在回合外检查最新发布版本。有效完成按可训练审计计数，异常/仅开始回合与之不同。新版本须匹配 contract、recipe 和归一化，并通过有限性/范围前向探针；加载失败且已有旧 Actor 时保留旧版并记录错误，首次加载失败则不能继续。

策略选择规则是 `latest_validated_not_best`：加载通过校验的最新版本，没有基于自主成功率自动选择最佳 checkpoint。回合内不切权重，启动恢复时重新加载磁盘最新有效 Actor。

| 数字 | 含义 |
| --- | --- |
| Learner `updates` | 已完成 Critic 更新次数 |
| `published_version` | Learner 确认写出的版本 |
| Actor `policy_version` | 执行端实际加载版本 |
| `complete_episodes` | 已完成且满足可训练条件的回合计数 |
| 累计已开始回合数 | 决定 300 回合预算，包含异常和已删除台账 |

### 14.2 完整 checkpoint

`learner.pt` 包含 Actor、Critic、target、温度、三组优化器、超参数、更新计数、recipe、contract、固定 BC 参考、来源和 Torch/NumPy/CUDA 随机状态。恢复时还检查 Actor/Critic 两份序列化编码器张量是否一致。

`actor.pt` 只包含执行所需 Actor 与契约/版本信息；单独复制它无法恢复 Critic、优化器、经验或完整训练。即使保存了模型随机状态，cached 工作集和独立在线探索随机序列也不保证跨重启位级复现。

### 14.3 正常停止与续跑

同一 run 的异步入口自动恢复，**没有单独 `--resume` 开关，也不要再次 prepare**。退出过程停止输出、收尾审计与推理、请求 Learner 保存退出，然后记录 CLOSED。主配置等待 Learner 退出上限 30 秒，超时强杀会记录 `learner_forced_kill`；此时必须检查最近完整 checkpoint 和数据状态。

Learner 若异常发生在更新中间，不发布可能只完成部分优化器步骤的状态，保留最近已发布完整版本。原始审计、索引、帧库与 checkpoint 仍需联合检查；不承诺强杀或断电零损失。

关闭本次 Actor/Learner 不会自动关闭独立传感器、ROS 接收端或监控服务。看到历史 `CLOSED` 只能证明那次退出记录，当前进程状态应另行核对。

### 14.4 删除台账与完整备份

`episode_removals.json` 使用 `omi-episode-removals-v1` schema 与 `started_episode_ids` 列表。累计已开始次数为活动原始回合 ID 与删除台账 ID 的并集；重复或非法台账拒绝，清理坏数据不返还 300 回合额度。

删除经验不会撤销已发生的梯度更新。10 月 24 日旧任务移除 5681 条经验后没有回滚 RL30897，后续另建的新任务应作为独立 run 判断。

完整备份需要 run、原始帧、replay 索引、checkpoint、配置以及所有外部引用来源。自包含、已停止会话可使用 [training_archive.sh](../../scripts/training_archive.sh) / [run_archive.py](../../src/omi_hil_rl/hil/run_archive.py) 打包校验；外部来源不会因为复制 run 目录就自动包含。外盘冷归档和本机训练目录的要求见[存储接口](../interfaces/local-storage.md)。

## 15. 操作入口与监控

### 15.1 命令的使用前提

以下从项目根目录执行，用于说明入口；本次编写没有执行训练或机器人命令。完整现场步骤以[SpacePilot 在线教程](../../tutorials/spacepilot_bc6148_online_rl.md)、[设备命令](../../tutorials/common_live_commands.md)和[接收端教程](../../tutorials/robot_controller.md)为准。

运行环境由 Python/PyTorch/CUDA、ROS 2、匹配的消息包、SpacePilot 驱动、相机/触觉 SDK 和机械臂 SDK 共同组成。`pyproject.toml` 记录 Python 包依赖，`bc` extra 包含 Torch，`train` extra 包含 SB3；当前 SAC 算法由项目自身实现，replay 仍使用相关数据结构依赖。只安装源码依赖并不能恢复厂商 SDK、模型权重和设备标定。跨机资源见[资源 manifest](../../manifests/resources.yaml)。

### 15.2 只读检查配置

```bash
bash scripts/run_async_rl.sh \
  --parameter configs/spacepilot_bc6148_online_rl.json \
  --run local/rl_training/spacepilot_bc6148_rl_20261024_215949 \
  --print-settings
```

始终核对显式 `--run`；省略时主 JSON 仍指向旧任务。打印参数不证明依赖、传感器或接收端已就绪。

### 15.3 从 BC 新建独立任务

目标目录须未存在，BC6148 产物和配置需先恢复到本机：

```bash
rl_run_dir="local/rl_training/spacepilot_bc6148_rl_$(date +%Y%m%d_%H%M%S)"
bash scripts/prepare_bc_rl.sh \
  --parameter configs/spacepilot_bc6148_online_rl.json \
  --run "$rl_run_dir"

# 完成现场准备后，在同一终端使用同一个目录
bash scripts/run_async_rl.sh \
  --parameter configs/spacepilot_bc6148_online_rl.json \
  --run "$rl_run_dir" \
  --execute --enable-policy
```

prepare 会创建初始化文件，在线命令会启动 Actor/Learner 并具备机器人动作输出能力。空池需要新采人工数据；Menu 松开时归还策略，不能当作整个系统停止。

### 15.4 恢复已有任务

既有进程正常退出、完整文件可用后，直接指定同一个 run：

```bash
bash scripts/run_async_rl.sh \
  --parameter configs/spacepilot_bc6148_online_rl.json \
  --run local/rl_training/spacepilot_bc6148_rl_20261024_215949 \
  --execute --enable-policy
```

固定 BC 评估应使用 [run_bc_episodes.sh](../../scripts/run_bc_episodes.sh)，该入口不启动 Learner，其 `--resume` 语义也与异步 RL 不同。单独离线 Learner 会更新模型；“不连接机器人”不等于只读查看。

### 15.5 网页和 RViz V2

```bash
# 另开终端，使用相同 run；端口已有服务时先核对，避免重复启动
bash scripts/view_training_monitor.sh \
  --run local/rl_training/spacepilot_bc6148_rl_20261024_215949 \
  --port 8768

# 独立现场可视化
bash scripts/view_grid_observation_live_v2.sh --hz 10
```

网页默认地址为 `http://127.0.0.1:8768/`。训练遥测约 2 Hz 写快照，`emitted_ns` 表示后台心跳，`progress_ns` 表示主循环报告的进展。WAIT_START、等待数据、等待额度有正常含义；心跳新鲜不能单独证明主循环未阻塞。

RViz V2 提供外部原图/ROI、腕部 ROI、双指 deformation/shear/depth 九图，另有 EEF/HUMAN/POLICY 三列 bar。EEF 是反馈 XYZ/RPY，动作列是 SDK 命令，单位和范围不同，条长不能直接比较。动作列显示最近收到值，不自行推断当前控制权。

外部 ROI 过期保留像素并标红 STALE；此显示行为不会修复训练入池。旧网页 `--sensor-status` 对接 V1 的 `status.json/dashboard.png`，不能直接当作 V2 接口。统一健康后台、RViz 摘要和训练网页共享状态仍属待实现方案。详见[可视化模块](visualization.md)。

## 16. 已有证据与待验收问题

### 16.1 可引用的历史结果

| 日期与对象 | 已记录事实 | 引用边界 |
| --- | --- | --- |
| 10 月 17 日 BC6148 | 9 个正常回合、1499 样本，全量训练 MSE 约 0.00223588 | 同数据拟合，没有独立最终测试集 |
| 10 月 17 日 23:29 旧任务 | 49 个有效完成回合、9308 条 online、Actor 加载 2750、Learner 更新 3367 | 逐文件运行快照，非事务一致最终汇总 |
| 10 月 17 日停止、18 日核验旧任务 | 67 个原始回合、66 个可训练、13360 条经验；两权重版本 4628，索引 quick_check 正常 | 保存与索引完整性检查，未逐一解码所有嵌套帧；43 个成功标记允许人工接管 |
| 10 月 24 日旧任务清理 | 20 回合、30 片段、5681 条移出活动数据；剩余 45994；RL30897 未回滚 | 清理数据不撤销旧模型影响，旧预算剩余 70 仅属于当时旧任务 |
| 10 月 24 日后续新任务 | 从 BC6148/空池新建；23:05 快照 Actor 6150、Learner 6472、已发布 6450 | 不证明今天仍运行，也不证明新任务后续数据均审计通过 |
| 10 月 17 日控制响应 | 特定四段归零后近停约 0.22–0.30 s、X 拖尾约 0.44–0.92 mm | 条件与算法见原证据，非一般停止性能保证 |

证据入口：[BC/在线快照](../evidence/spacepilot_bc_rl_20261017/README.md)、[停止核验](../evidence/spacepilot_rl_stopped_20261018/README.md)、[断流清理](../evidence/external_camera_outage_20261024/README.md)、[控制响应](../evidence/control_response_20261017/README.md)、[当前摘要](../current.md)。

### 16.2 软件验证、现场试用与自主评估

已有单元/集成测试覆盖路由、仲裁、恢复、缓存和选择性训练。项目摘要登记的 10 月 26 日提交前验证为 V2 相关 35 项通过、删除台账/训练相关 28 项通过及 2 项 CUDA 跳过；10 月 24 日 GUI/故障注入为隔离 ROS 证据。这些记录不构成本次新测试，更不能替代长期真机验收。

| 待完成问题 | 当前影响 | 验收应提供的证据 |
| --- | --- | --- |
| 输入新鲜度硬门控 | 缓存旧图仍可能用于决策/入池 | 断流、低频、恢复注入；逐路年龄、帧标识与受影响回合关联 |
| 统一健康状态 | 网页与 V2 各自观察，故障归因链不完整 | 故障开始/恢复时间、组件进展、影响回合与处置记录 |
| SDK 提交返回值与停止 | 接受/本地提交和真实运动完成不同 | 同时钟命令、SDK 耗时/返回值、目标与反馈记录 |
| 时钟与物理输入解释 | header 新鲜不保证曝光新鲜，触觉数值未必为标定力 | 源时钟/接收时钟对照、已知接触方向与基线实验 |
| 自主策略能力 | 人工成功标签无法隔离策略贡献 | 固定权重、独立初态、无接管评估和完整失败统计 |
| 触觉解冻收益 | 实现可训练不等于效果提升 | 控制其他变量的冻结/解冻对照与多次独立评估 |
| 长时间系统运行 | 短测无法覆盖 GUI/GPU/存储长期竞争 | 长时延迟、丢帧、RSS/显存、写盘和恢复记录 |

待办详细定义见[健康监控设计](../design/system-health-monitoring.md)与[传感器验收设计](../design/sensor-validation.md)。

## 17. 素材清单

以下素材按实际用途列出，便于写报告、做演示或继续补图。仓库素材在本次工作区已确认存在；历史 local 路径尚未恢复。证据包及 SHA256SUMS 覆盖文件保留原字节，补充说明应另写文件。

### 17.1 可直接引用的当前说明和真机素材

| 素材 | 路径 | 用途与范围 |
| --- | --- | --- |
| 当前系统流程图 | 本文第 2 节 Mermaid | 展示独立进程、执行与数据学习闭环 |
| 当前网络结构图 | 本文第 5 节 Mermaid | 展示双相机 current/history、触觉、状态和共享编码器 |
| 触觉表征流程图与通道表 | 本文第 4.3 节 | SDK 场 → 区域平均 → 双指十通道 → 十槽 → 标准化 → CNN；可用于触觉专项说明 |
| 当前回合流程图 | 本文第 8 节 Mermaid | 展示 after-inference、回合结束和换权重边界 |
| 真机控制响应图 | [response.png](../evidence/control_response_20261017/response.png) | 命令 X 速度、反馈 X 位置/速度、四段归零衰减 |
| 控制响应定量结果 | [analysis.json](../evidence/control_response_20261017/analysis.json) | 阈值、平滑窗口、采样间隔、原始哈希和逐段结果 |
| BC6148 与在线训练快照 | [snapshot.json](../evidence/spacepilot_bc_rl_20261017/snapshot.json) | 数据规模、BC 比较、训练/加载版本、实际参数与来源哈希 |
| 当时使用的配置/按键 | [settings.json](../evidence/spacepilot_bc_rl_20261017/settings.json)、[buttons.json](../evidence/spacepilot_bc_rl_20261017/buttons.json) | 10 月 17 日证据副本；当前设置另读 configs |
| 停止后完整性核验 | [snapshot.json](../evidence/spacepilot_rl_stopped_20261018/snapshot.json) | 权重、优化器、索引、回合计数和退出状态 |
| 断流审计 | [outage_audit.json](../evidence/external_camera_outage_20261024/outage_audit.json) | 受影响回合和旧图问题依据 |
| 清理及恢复抽样验证 | [cleanup_result.json](../evidence/external_camera_outage_20261024/cleanup_result.json)、[buffer_validation.json](../evidence/external_camera_outage_20261024/buffer_validation.json)、[reference_validation.json](../evidence/external_camera_outage_20261024/reference_validation.json) | 清理范围、缓存抽样、引用与哈希验证；不代表新梯度训练或自主效果 |
| 当前主参数与按键模板 | [主 JSON](../../configs/spacepilot_bc6148_online_rl.json)、[SpacePilot 预设](../../configs/spacepilot_hil_oct17.json) | 制作配置表和按键说明 |

真机控制响应图预览：

![2026-10-17 特定条件下的真机 X 指令、反馈及归零衰减](../evidence/control_response_20261017/response.png)

图注应保留日期、200 Hz/模式 3 等原始实验条件；原始记录不含物理松手时间和全部 SDK 目标，不能把曲线偏移单独命名为纯网络时延。

Mermaid 源码就在本文，支持 Mermaid 的 Markdown 阅读器可直接渲染；不支持时仍可阅读相邻表格与流程解释。导出报告时可将这四图渲染成 SVG/PNG，无需改写历史证据图。

### 17.2 已有旧流程图和 PDF

| 素材 | 文件 | 使用说明 |
| --- | --- | --- |
| 执行与采集流程图 | [rl-execution-flow.png](../../output/pdf/rl-execution-flow.png) | **图面日期 2026-10-07**，用于演进对照 |
| 数据与学习流程图 | [rl-learning-flow.png](../../output/pdf/rl-learning-flow.png) | **图面日期 2026-10-07**，用于早期设计说明 |
| 两页框架 PDF | [rl-human-in-the-loop-framework.pdf](../../output/pdf/rl-human-in-the-loop-framework.pdf) | 汇总上述两图的历史演示材料 |

这些文件虽仍在仓库，内容并非当前状态。旧执行图写有“开始时清理并预热十帧历史”，当前 Start 已保留真实历史；旧图还按 RB 先分支再推理，并将部分路由/在线交接标为待接，均需按当前实现更新。旧学习图的“更新额度待补”“持续在线闭环尚未完成”等表述也只属于当时阶段。复用外观时应据本文重新制作，保留原件作为历史素材。

### 17.3 仿真素材

| 文件 | 可说明的内容 |
| --- | --- |
| [a_reach_policy.gif](../evidence/a_reach_policy.gif) | MuJoCo A 臂到达策略演示 |
| [a_reach_policy.png](../evidence/a_reach_policy.png) | 仿真轨迹/策略图 |
| [a_reach_policy_improvement.png](../evidence/a_reach_policy_improvement.png) | 仿真实验改善图 |
| [a_reach_sac_policy_improvement.png](../evidence/a_reach_sac_policy_improvement.png) | 仿真 SAC 对比图 |

这组可用于项目背景或说明独立仿真路线，图注必须标明“仿真”，不能用作真机 RL 效果视频或自主成功证据。对应机制见[仿真模块](simulation.md)。

### 17.4 历史原始素材与本地依赖

本次工作区未发现 `local/`，以下是文档/manifest 登记的位置，**不是本次确认可打开的文件**。跨机路径、外盘映射与恢复说明见 [resources.yaml](../../manifests/resources.yaml) 和[本地存储接口](../interfaces/local-storage.md)。

| 素材 / 依赖 | 历史位置 | 恢复时应同时保留 |
| --- | --- | --- |
| SpacePilot 原始示范 | `local/rl_episodes/spacepilot_response_20261017_213359` | 原始回合、命令/回执、audit、帧库与来源信息 |
| BC6148 权重与拟合产物 | `local/rl_training/spacepilot_bc_20261017_213359_2000_4000` | actor、config、recipe、阶段报告和来源哈希 |
| 旧/新在线任务数据 | 第 3.3 节两条 RL run 路径 | checkpoint、catalog、原始帧、片段、参数和所有外部引用 |
| 控制响应原始 JSON | `local/diagnostics/control_response/20261017_193243_851241.json` | 原始 JSON；若分析 SDK 告警，还需对应接收端日志 |
| 断流隔离备份 | `local/archives/camera_outage_20261024_20_episodes` | 数据、清理前索引/权重及校验清单；这是局部备份，不是完整 run |
| 现场 RViz 截图/会话 | manifest 登记 `local/grid_live_review`；V2 以实际会话输出目录为准 | 截图、状态、RViz 配置、采样日期；历史现场画面不能无数据重造 |
| 外部/腕部 ROI 静态预览 | 工作区同级 `../camera_roi_preview` | 来源图和裁剪参数；预览 JPEG 不是规范训练数据 |
| 代表 rosbag | `../representative_rosbag/october` | metadata、全部 MCAP/压缩卷、匹配消息包和回放依赖 |
| 触觉重建样本 | `local/tactile/record010_offline_fields_confirmed_v3` | 数值 NPZ、基准和 provenance；见资源 manifest |
| SERL 预训练骨干 | `local/pretrained/serl_resnet10` | 原始权重、转换权重与数值校验/来源信息 |
| SDK 与本地构建 | `local/vendor/optical_module_pu`、相关 ROS workspace | 匹配厂商库和来源清单；ROS build/install 按目标环境重建 |
| 设备专属设置 | SpacePilot local profile、夹爪/相机/触觉标定 | 实体 ID、序列号、标定版本与现场确认 |

### 17.5 值得补充的报告素材

当前仓库没有可直接引用为“本主线无接管自主效果”的真机视频。若后续制作技术报告，可按下表补采；以下为素材建议，尚未完成。

| 建议素材 | 内容要求 | 对应价值 |
| --- | --- | --- |
| 真机全景照片 | A 臂、外部/腕部相机、触觉夹爪、SpacePilot 的位置标注 | 解释硬件构成与视角 |
| 同一时刻模型输入拼图 | 外部/腕部 ROI、双指五通道数值、EEF 和 mask；附 run/回合/reference | 展示机器真正消费的输入 |
| 无接管评估视频 | 固定权重、任务初态、全程控制来源和明确成功判据 | 支撑自主能力结论 |
| 人工接管时序图 | Menu 边沿、推理完成、来源、ROS 发送、回执、反馈 | 解释 after-inference 延迟与实际交接 |
| 当前训练曲线 | 从完整日志提取 Critic/Actor/BC loss、Q、接管比例、版本和奖励命中 | 分析学习过程，避免只截最后一个值 |
| 冻结/解冻对照 | 同一数据协议、独立初态、多次评估 | 判断触觉训练是否改善策略 |
| 新鲜度故障注入图 | 断流开始/恢复、图像帧标识、数据准入和动作处置 | 验收未来门控，而非只展示 STALE 文字 |

### 17.6 HIL-SERL 外部参考素材

| 素材 | 来源 | 可用于说明什么 |
| --- | --- | --- |
| 参考论文及补充实验 | [arXiv:2410.21845v1](https://arxiv.org/html/2410.21845v1) / [PDF](https://arxiv.org/pdf/2410.21845v1) | 论文方法、Table 1、附录任务参数；第 19 节给出项目对照 |
| 系统图与学习曲线 | 原文 Figure 2、Figure 4 和附录 E | 原版架构、成功/耗时/接管比例；不能作为本项目训练曲线 |
| USB 相机输入示例 | 原文 Figure 11 | 原版策略视角和 ROI，与我们的外部/腕部双视角区分 |
| 自主执行、扰动和训练视频 | [作者项目主页](https://hil-serl.github.io/) 的 Autonomous Rollouts、Robustness、Training Timelapse、100 Trials 栏目 | 观察原版实验及失败恢复行为；网页视频不是 OMI 真机素材 |
| 固定版本官方实现 | [hil-serl，c32939b](https://github.com/rail-berkeley/hil-serl/tree/c32939bccb65f3b8c43a9f9add3d322d4ab0264a) | 与仓库参考版本一致的训练脚本、USB 参数和 buffer 实现 |

论文 v1 页面标注 CC BY 4.0；引用或改绘其图表时保留作者、题名、版本、来源与许可，并注明改绘/节选。本文实验表是对作者公开结果的整理，不是本项目测量。本次只登记外部素材链接，没有把第三方整篇论文或视频复制进项目证据包。

## 18. 代码与测试索引

下表给出进一步核对实现的入口。测试文件说明覆盖范围，**本次仅编写文档，没有重新运行这些训练/硬件测试**。

| 主题 | 代码 | 相关测试 |
| --- | --- | --- |
| 配置合并与初始化 | [run_settings.py](../../src/omi_hil_rl/hil/run_settings.py)、[prepare_bc_rl.py](../../src/omi_hil_rl/hil/prepare_bc_rl.py) | [test_run_settings.py](../../tests/test_run_settings.py)、[test_weights_only_rl.py](../../tests/test_weights_only_rl.py) |
| 异步进程与回合预算 | [async_training.py](../../src/omi_hil_rl/hil/async_training.py) | [test_async_training.py](../../tests/test_async_training.py)、[test_episode_removals.py](../../tests/test_episode_removals.py) |
| 观测与十帧窗口 | [stack_shadow.py](../../src/omi_hil_rl/training/stack_shadow.py)、[eef_bc_grid.py](../../src/omi_hil_rl/training/eef_bc_grid.py) | [test_start_history.py](../../tests/test_start_history.py)、[test_observation_driven_control.py](../../tests/test_observation_driven_control.py) |
| current/history 编码器 | [eef_bc_stack.py](../../src/omi_hil_rl/training/eef_bc_stack.py)、[serl_resnet10.py](../../src/omi_hil_rl/training/serl_resnet10.py) | [test_eef_stack.py](../../tests/test_eef_stack.py)、[test_serl_alignment.py](../../tests/test_serl_alignment.py) |
| SAC 与选择性训练 | [networks.py](../../src/omi_hil_rl/hil/networks.py)、[learner.py](../../src/omi_hil_rl/hil/learner.py) | [test_protected_rl.py](../../tests/test_protected_rl.py)、[test_selective_encoder_rl.py](../../tests/test_selective_encoder_rl.py) |
| 后台推理与仲裁 | [policy_pipeline.py](../../src/omi_hil_rl/hil/policy_pipeline.py)、[periodic_control.py](../../src/omi_hil_rl/hil/periodic_control.py) | [test_policy_pipeline.py](../../tests/test_policy_pipeline.py)、[test_arbitration_modes.py](../../tests/test_arbitration_modes.py) |
| 动作路由与探索 | [alternating.py](../../src/omi_hil_rl/hil/alternating.py)、[exploration.py](../../src/omi_hil_rl/hil/exploration.py) | [test_command_routes.py](../../tests/test_command_routes.py)、[test_exploration.py](../../tests/test_exploration.py) |
| SpacePilot 输入 | [operator_input.py](../../src/omi_hil_rl/real/operator_input.py) | [test_spacepilot_hil_input.py](../../tests/test_spacepilot_hil_input.py)、[test_spacepilot_response.py](../../tests/test_spacepilot_response.py) |
| 周期样本准入 | [periodic_replay.py](../../src/omi_hil_rl/hil/periodic_replay.py)、[replay_sources.py](../../src/omi_hil_rl/training/replay_sources.py) | [test_periodic_control.py](../../tests/test_periodic_control.py)、[test_command_timing.py](../../tests/test_command_timing.py) |
| 帧库与持久交接 | [observation_storage.py](../../src/omi_hil_rl/hil/observation_storage.py)、[exchange.py](../../src/omi_hil_rl/hil/exchange.py) | [test_observation_storage.py](../../tests/test_observation_storage.py)、[test_async_episode_spool.py](../../tests/test_async_episode_spool.py) |
| 共享缓存与恢复 | [cached_replay.py](../../src/omi_hil_rl/training/cached_replay.py)、[run_archive.py](../../src/omi_hil_rl/hil/run_archive.py) | [test_cached_replay.py](../../tests/test_cached_replay.py)、[test_run_archive.py](../../tests/test_run_archive.py) |
| SDK 转换与接收端 | [sdk_action.py](../../src/omi_hil_rl/real/sdk_action.py)、[delta_ctrl_node.py](../../ros2/arm_delta_cmd/arm_delta_cmd/delta_ctrl_node.py) | [test_sdk_action.py](../../tests/test_sdk_action.py)、[test_receiver_preflight.py](../../tests/test_receiver_preflight.py) |
| 训练网页与 RViz | [telemetry.py](../../src/omi_hil_rl/hil/telemetry.py)、[training_monitor.py](../../src/omi_hil_rl/hil/training_monitor.py)、[grid_live_v2.py](../../src/omi_hil_rl/real/grid_live_v2.py) | [test_training_monitor.py](../../tests/test_training_monitor.py)、[test_grid_live_v2_control.py](../../tests/test_grid_live_v2_control.py) |

文档维护后运行：

```bash
python3 scripts/check_documentation.py
```

该检查覆盖仓库 Markdown 链接和锚点，并单列外部资源缺失。若改动目录或链接，还需检查迁移映射与非 Markdown 引用；证据文件的校验按各自 `SHA256SUMS` 执行。后续实现变化应先更新事实来源，再同步本文涉及的配置、公式、流程和素材说明。

## 19. HIL-SERL 参考论文与实验对照

### 19.1 参考对象与版本

本仓库参考的是 Jianlan Luo、Charles Xu、Jeffrey Wu、Sergey Levine 的 **Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning**，系统名为 **HIL-SERL**。本节核对 **arXiv:2410.21845v1，2024-10-29**，沿用项目原始参考版本，避免将论文结果与后续仓库变化混在一起。[论文原文](https://arxiv.org/html/2410.21845v1)

官方代码固定为 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`，与本仓库 [third_party/serl/NOTICE.md](../../third_party/serl/NOTICE.md) 登记一致。本次重新查看了该 commit 的训练脚本、默认设置、USB 配置、SAC 和 memory-efficient buffer；没有运行原版训练。既有[参考核查归档](../archive/online-rl/records/training/evolution/hil-serl-reference.md)中的“OMI 尚无图像/接管”等说法只描述当时开发阶段，本项目现状以本文为准。

以下将**论文实验事实、固定 commit 的实现、OMI 当前实现、拟议实验**分别说明。HIL-SERL 是本文的系统参考；RLPD 是其采用的先验数据混合 RL 方法，不能把三个名称视为同一份完整实现。

### 19.2 原版如何使用 Demo 和在线纠正

作者项目说明的流程是：采集成功/非成功图像训练奖励分类器；采少量完整示范初始化 Demo 池；开始在线 RL，必要时用 SpaceMouse 纠正；策略改善后逐步减少接管。[作者方法说明](https://hil-serl.github.io/)

固定版本的 `train_rlpd.py` 有两条数据通道：所有在线 transition 进入 online pool，人工替换的 transition 还进入 intervention/Demo pool；被替换的策略候选不会冒充本步实际动作。Learner 将两池各半批拼接后做 RL 更新。初始 demo 以 pickle transition 读入 Demo pool；它不是本项目的 BC6148 checkpoint 初始化流程。[官方训练脚本](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/train_rlpd.py)

原版 SAC 的 Actor 目标为 Q 与熵正则，代码没有我们在线 Actor loss 中的 `10×人工动作MSE`。这一区别很重要：**原版主要将示范作为带有动作后果的 RL 数据使用；我们额外要求策略在人工观测上拟合人工动作。** 相近的双池结构，并不意味着损失函数完全相同。[官方 SAC 实现](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/serl_launcher/serl_launcher/agents/continuous/sac.py)

根据本项目实现，BC 附加项可以限制策略偏离人工动作，但也可能限制 RL 找到不同于示范的动作；这是需要实验检验的权衡，不是已证明的性能改善。固定 BC 参考仅用于漂移诊断，不能把它写成原版 HIL-SERL 或当前 OMI 的在线教师打分器。

### 19.3 论文的训练与评估设置

论文通常使用 20–30 条初始示范。奖励分类器的典型数据量约为 200 个正例、1000 个负例，并补充误报/漏报样本；附录 B 给出预训练 ResNet-10、两层 MLP、交叉熵、Adam lr `3e-4`、100 次训练迭代。分类器判别任务成功，不直接回归机器人动作。[原文 §3.5、附录 B](https://arxiv.org/html/2410.21845v1)

实验计算使用单张 RTX 4090；论文训练时长包括脚本运动、策略交互、计划停顿和计算，不能换算成同等时长的连续采样。多数最终指标来自每任务 100 次评估，IKEA 整体装配为 10 次。训练曲线对 20 回合取移动平均，接管率按回合内人工接管步数除以总步数定义。[原文 §4.3、Figure 4](https://arxiv.org/html/2410.21845v1#S4.SS3)

Table 1(a) 中名为 BC 的比较，大多数任务实际采用与 RL 示范及干预规模匹配的 HG-DAgger 流程；Jenga 和翻转例外，分别采用 50、200 条示范的普通 BC。Table 1(b) 的固定 BC/DP 及若干 RL 基线又使用 200 条示范。读结果时必须连同基线数据预算，不能将所有 BC 列解释成相同训练方案。[原文 Table 1 与 §4.5](https://arxiv.org/html/2410.21845v1#S4.SS5)

### 19.4 与本项目讨论最相关的任务细节

以下为论文附录中的选定任务参数，数值为作者报告。全部环境更新频率均为 10 Hz，MLP 为 256×256；表中随机范围沿用论文表述，未擅自转换成正负半径。

| 参数 | RAM 插入（表 2） | USB 抓取插入（表 4） | 仪表板装配（表 8） |
| --- | --- | --- | --- |
| 初始示范 | 20 条 | 20 条 | 20 条 |
| 动作 | 六维末端 twist | 六维 twist + 离散夹爪 | 双臂十二维 twist + 离散夹爪 |
| 观测摘要 | 两腕部图、TCP 位姿/速度/力矩相关量 | 两腕部及侧视图、TCP 状态、夹爪状态 | 腕部及侧视图、双臂相关状态、夹爪状态 |
| 回合最大步数 | 100 | 120 | 200 |
| 复位方式（附录表） | 脚本 | 脚本 | 人工 |
| 随机化范围 | x/y 4 cm，rz 6° | x/y 2 cm，rz 10° | x/y 2 cm |
| RL transition 总量 | 32000 | 50000 | 36000 |
| discount | 0.97 | 0.98 | 0.97 |
| 学习率 | `3e-4` | `3e-4` | `3e-4` |
| 奖励分类器准确率 | 97% | 96% | 98% |

来源：[论文附录 A，表 2、4、8](https://arxiv.org/html/2410.21845v1)。这里的机器人 `tcp_force/tcp_torque` 不是本项目的双指空间触觉阵列。分类器准确率也不是策略任务成功率。

原文 §3.5 举例提到 USB 人工复位，而附录表 4 写 scripted reset；固定代码还包含 USB 专属复位过程。因此只引用表 4 时应注明出处，复现时查具体实验代码和现场流程，不能把文章中的例子当作所有阶段唯一复位方式。

固定 commit 的 USB 配置进一步规定：三路策略视图，独立侧面 crop 用于奖励分类器，`obs_horizon=1`；成功判定同时检查分类器 sigmoid 大于 0.7 与状态条件，另有夹爪分支的切换惩罚设置。其网络输入、奖励判据和夹爪学习都与 OMI 不同。[官方 USB 配置](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/experiments/usb_pickup_insertion/config.py)

Jenga 和翻转属于需要另外说明的动态任务：附录表 11/12 使用部分前馈 wrench 分量作为动作。Jenga 使用 30 条初始示范、不做实时纠正、回合末人工标奖，最长 20 步；翻转使用 20 条初始示范和奖励分类器。不能把这些任务一律描述成“末端位姿增量 + 在线人工接管 + 分类器奖励”。[原文 §4.2、附录 A.10/A.11](https://arxiv.org/html/2410.21845v1)

### 19.5 训练结果与 Demo/干预消融

从 Table 1(a) 节选。BC 列按该表的实际基线协议解释；下面的 100% 只是指定评估集内的结果，不表示无限次运行可靠性。

| 任务 | 作者训练时长 | BC/HG-DAgger 成功率 | HIL-SERL 成功率 | 基线 → RL 完成时间 |
| --- | --- | --- | --- | --- |
| RAM 插入 | 1.5 h | 29% | 100% | 8.3 → 4.8 s |
| USB 抓取插入 | 2.5 h | 26% | 100% | 13.4 → 6.7 s |
| 仪表板装配 | 2 h | 41% | 100% | 20.3 → 8.8 s |
| 同步带装配 | **6 h** | 2% | 100% | 9.1 → 7.2 s |
| 物体翻转 | 1 h | 46% | 100% | 3.9 → 3.8 s |

来源：[论文 Table 1(a)](https://arxiv.org/html/2410.21845v1#S4.SS3)。同步带是“多数任务约 1–2.5 小时”的明确例外。成功率、完成时间和训练墙钟时间分别表示效果、执行效率和训练成本。

Table 1(b) 中，最直接回答“示范和在线纠正是否必要”的消融是：

| 任务 | 无示范、无纠正 | 有示范、无在线纠正 | 完整 HIL-SERL |
| --- | --- | --- | --- |
| RAM 插入 | 0% | 48% | 100% |
| 仪表板装配 | 0% | 0% | 100% |
| 物体翻转 | 0% | 100% | 100% |

无纠正组将离线示范增加到 200 条，仍未使前两个任务达到完整方法的结果；翻转则没有显示同样的干预收益。这说明在这些特定任务和预算下，单纯增加离线示范不能普遍替代在线纠正；不能推导成“所有任务必须实时接管”。[论文 Table 1(b)、§4.5](https://arxiv.org/html/2410.21845v1#S4.SS5)

同表的其他基线提供了不同使用人工数据的对照：

| 任务 | 固定 BC | Diffusion Policy | HG-DAgger | IBRL | Residual RL | DAPG |
| --- | --- | --- | --- | --- | --- | --- |
| RAM 插入 | 12% | 27% | 29% | 75% | 0% | 8% |
| 仪表板装配 | 35% | 18% | 41% | 0% | 0% | 18% |
| 物体翻转 | 46% | 56% | 46% | 95% | 97% | 72% |

来源：[论文 Table 1(b)](https://arxiv.org/html/2410.21845v1#S4.SS5)。这些是作者设定下的比较，不能据此对所有任务宣布某算法无效，也不能将我们的 `SAC + BC loss` 直接等同为完整 DAPG 或 IBRL。

结合本项目机制，可以提出一个待检验的解释：在线纠正补充的是策略实际偏离后到达的状态，更多完整示范未必覆盖这些状态；RL 利用真实后果学习价值，而 BC 主要拟合动作。这个解释不代表本文已经完成 OMI 数据覆盖或因果收益分析。

### 19.6 官方 buffer 与更新频率如何对照

固定版本默认 `batch_size=256`、每池容量 `200000`、`cta_ratio=2`、online 开始训练门槛 100。它是原版代码默认，并不代表论文每次实验都完整记录了相同运行时覆盖。[默认配置](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/experiments/config.py)

原版两池是两个独立的 `MemoryEfficientReplayBufferDataStore`，在线人工数据会分别插入两处。其 memory-efficient 机制对指定图像键复用相邻前后帧，采样时重建窗口；这与 OMI 的“磁盘完整槽内容去重 + RAM transition 双流共享”不同。原版容量数字是 ring 位置数，包含边界/历史辅助位置，不能机械理解为等量有效 transition 或整池 GPU 张量。[官方帧复用实现](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py)

原版 `steps_per_update=50` 对应 Learner 外循环发布间隔；`cta_ratio=2` 时每轮先做一次 Critic-only，再做一次 Critic+Actor，因此约对应 100 次 Critic 更新。OMI 的 `publish_every=50` 直接按 Critic 更新计数。原版 Actor 通过网络回调接收参数，没有 OMI 的“每新增十个有效完成回合检查加载”门槛。两个配置都写 50，不代表更新/发布节奏相同。[官方 learner 与 actor 回调](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/train_rlpd.py)

### 19.7 与 OMI 当前主线的逐项差异

| 维度 | 参考论文 / 固定官方版本 | OMI 当前主配置 |
| --- | --- | --- |
| 数据起点 | 少量示范初始化 Demo pool | BC6148 权重继承，原 1499 条示范不导入，新两池为空 |
| 人工在线数据 | 在线 pool + Demo pool | 来源资格相同，底层 transition 共享、驻留集合独立 |
| Actor 学习 | Q + 熵目标 | Q + 熵 + `10×人工动作MSE` |
| 训练初期 | 官方脚本按 online 门槛启动 | 另有 1000 次 Critic 预热与选择性触觉解冻 |
| 奖励 | 多数任务为图像分类器；Jenga 例外 | 人工成功按钮，合格末条 1，其余 0 |
| 输入 | 任务相关相机与机器人状态 | 双相机 + 双指十通道数值场 + EEF + 十槽历史 |
| 触觉 | USB 的机器人力/力矩估计不等于触觉阵列 | deformation/shear/depth 空间分布，当前无标定力保证 |
| 夹爪 | USB 等任务学习离散夹爪分支 | 人工夹爪，不在六维策略动作中 |
| 正常 batch | 默认 256，两流各 128 | 64，两流各 32，另采 human batch |
| 存储 | 两个独立内存 replay，指定图像键帧复用 | 原始帧留盘 + SQLite + 字节预算 RAM 工作集 |
| 异步通信 | JAX/Flax、agentlace 网络交接 | PyTorch、单主机子进程与磁盘交接、ROS 控制 |
| 换权重 | 网络回调接收 | 回合外按有效完成回合计数检查 |
| 结果地位 | 作者论文中的评估结果 | 本项目采集/训练已实现，自主效果需独立验收 |

原版事实由本节相邻官方来源支持，OMI 事实见本文第 3–14 节及对应代码。以上差异意味着本项目是参考 HIL-SERL 思路的适配实现，不能把论文的成功率、训练时间或消融结论当作 OMI 的验收结果。

### 19.8 可以据此设计的本项目实验

以下是建议实验，尚未执行；应在新 run、明确数据与动作契约后开展，不能修改正在使用的证据或混用断流污染数据。

| 想回答的问题 | 对照设置 | 主要观察 |
| --- | --- | --- |
| 在线 RL 是否优于初始 BC | 固定 BC6148 与指定 RL checkpoint，使用同一独立初态集合 | 无接管成功率、完成时间、失败类型 |
| 在线纠正是否有收益 | 在同一初始化与可比预算下设计有/无纠正组；保留统一现场停止规则 | 自主效果、接管步数/时长、恢复状态覆盖 |
| 原始示范是否应留在 Demo | 明确比较 weights-only 与显式导入同一合格 seed 数据 | 起步所需新数据、稳定性、旧数据偏置；必须报告数据预算差异 |
| 附加 BC 项是否必要 | 相同数据协议下比较 `bc_weight=0` 与选定非零值 | 自主效果、动作漂移、Q 和人工动作误差，而非只比 BC loss |
| 触觉 CNN 解冻是否有益 | 视觉/融合与其余设置一致，仅改触觉训练开关 | 独立评估与扰动恢复；同时检查输入新鲜度 |
| Demo/RL 比例如何影响学习 | 需先实现并验证可配置采样比，再用固定数据预算比较 | 人工样本实际占比、正奖励命中、训练稳定性与最终自主效果 |

报告至少记录代码版本、run、初始权重哈希、数据来源/质量、演示与干预数量、Critic/Actor 更新数、训练墙钟时间、评估次数及完整成败数。动态任务与精密装配应按任务分别分析；不得从“训练曲线上接管下降”直接推算无接管泛化效果。
