# StereoTacFormer 精密插拔系统开发与调试文档

本文档面向负责调试与二次开发的工程师，说明当前生产版本的整体架构、核心源码模块、多模态数据契约、在线残差强化学习流程、运行期安全保护机制、启动方式及常见开发切入点。

---

## 1. 系统总览

本系统是一套面向精密接触装配任务（以光模块插入笼口为例）的多速率视-力-触觉闭环控制系统，采用 **“冻结多模态 Transformer 底座（10 Hz）+ 轻量在线残差强化学习（后台 GPU）+ 确定性安全护盾与底层伺服（200 Hz）”** 的分层架构：

- **底座策略（`StereoTacFormerPolicy`）**：参数量约 `10.40M`，融合头部校正双目、腕部近景、100 Hz 六维外力/力矩与双指 `16×24` 触觉，保留 `2.0 s` 因果历史记忆并具备双路零延迟快反旁路，在 3 核 CPU 上单帧推理耗时约 `10.9 ms`（远小于 `100 ms` 控制周期）。
- **在线残差学习（`ResidualRLPDLearner` / `ResidualRLPDWorker`）**：完全冻结底座权重，仅在 `256` 维统一隐状态 `ctx` 上训练有界 6 轴残差头 `ResidualActorHead`，通过保守 Q 学习（CQL）、示范约束、冻结锚点信任域及上线前安全审计回滚机制，实现回合间无感热更新。
- **硬件解耦与安全闭环**：观测录包进程（`observer`）、策略执行前端（`actor`）、后台 GPU 训练进程（`residual_worker`）与底层机械臂驱动（`delta_ctrl_node`）完全进程隔离；执行前端支持 SpacePilot 实体按键一键人工接管、硬实时超时停机、力觉保护与防停滞机制。

```mermaid
flowchart LR
    subgraph Sensors["传感器与底层硬件"]
        HS["头部双目相机\n/omi/head_stereo/jpeg"]
        WC["腕部相机\n/omi/wrist/color/jpeg"]
        TC["双指触觉 16x24x5\n/omi/tactile_grid24x16/*"]
        ARM["左臂 200Hz 伺服\ndelta_ctrl_node"]
    end

    subgraph Runtime["实时闭环 (CPU / ROS 2)"]
        OBS["观测与组包服务\nobserver.py\n(Port 8791 + MCAP raw_bag)"]
        ACT["策略执行前端\nactor.py (10 Hz)\nStereoTacFormer + force_guard + SpacePilot"]
    end

    subgraph OnlineRL["后台在线学习 (GPU)"]
        WRK["残差学习进程\nresidual_worker.py\n(CQL + 锚点信任域 + 安全审计)"]
        IDX["原子权重索引\nlatest_actor.json"]
    end

    DASH["只读伴随看板\ncompanion_dashboard.py\n(Port 8792)"]

    HS --> OBS
    WC --> OBS
    TC --> OBS
    ARM -- "200Hz 关节/外力矩反馈" --> OBS
    OBS -- "10Hz 原生观测包\nnative_packet" --> ACT
    ACT -- "6轴增量指令 (A系->基座系)" --> ARM
    OBS -- "已完成回合 native_episode.npz" --> WRK
    WRK -- "通过安全审计后原子导出" --> IDX
    IDX -- "回合间自动热加载" --> ACT
    OBS --> DASH
    WRK --> DASH
    ACT --> DASH
```

### 1.1 任务坐标系（A-Frame）约定

所有策略输出与外力/力矩观测均定义在 **A 系（`front_metal_upper_midpoint_v1`）** 下，而非机械臂末端法兰坐标：
- **原点 `A`**：光模块最前端上金属边中点（位于插入前端平面上）；
- **`+X`**：沿模块宽度横向；
- **`+Y`**：指向模块顶部/标定标记一侧（竖直向上）；
- **`+Z`**：沿插入前进方向（从后指向前）。

每次重新夹持后，操作者通过数字键 `2` 触发视觉重估 `T_E_A`（末端到 `A` 点的刚体变换）及力偏清零（`tare`），使策略对夹爪手内夹持偏差保持几何不变性。

---

## 2. 代码目录与核心模块清单

下文路径均相对于交付包根目录。当前版本涉及的核心源码、脚本、配置与测试文件如下：

### 2.1 核心算法与策略模块（`src/omi_hil_rl/a_insertion/multirate/`）

| 文件路径 | 核心类 / 函数 | 职责说明 |
| :--- | :--- | :--- |
| `multirate/__init__.py` | `SCHEMA`, `PERIOD_NS`, `STATE_DIM`, `WINDOW` | 多速率契约常量（`100 ms` 周期、`25` 维原生状态向量） |
| `multirate/stereo_tacformer.py` | `StereoTacFormerPolicy`, `StereoTacFormerCachedPolicy`, `EpipolarStereoBlock`, `RelativeCausalBlock`, `ActionChunkDecoderBlock`, `save_stereo_tacformer_checkpoint` | **核心策略模型与流式推理封装**，包含完整网络定义、滑窗缓存推理、整回合离线评估、运行期 `force_guard` 与 `anti_stall` |
| `multirate/stereo_spatial.py` | `SpatialSoftmax`, `ResidualActorHead`, `WRENCH_COLS`, `DEFAULT_CHUNK_K`, `augment_stereo_consistent` | 公共基础组件（亚像素 `SpatialSoftmax`、有界残差头、双目一致性数据增强、力觉通道索引） |
| `multirate/model.py` | `CachedPolicy.load` | 统一检查点加载分发器（依据 `architecture == 'stereo_tacformer_v1'` 自动实例化 `StereoTacFormerCachedPolicy`） |
| `multirate/residual_rlpd.py` | `ResidualRLPDConfig`, `ResidualRLPDLearner`, `encode_episode_for_residual`, `validate_stereo_descendant`, `compute_step_smoothness_cost` | **在线残差强化学习引擎**（纯 PyTorch，不依赖 ROS/硬件），负责经验回放、Q 集成学习、策略更新、安全审计与血缘校验 |
| `multirate/residual_worker.py` | `ResidualRLPDWorker`, `_load_native_npz`, `classify_episode_outcome`, `is_noisy_slip_success` | 独立后台 GPU 轮询训练服务，自动发现新回合、过滤异常轨迹、执行在线更新、安全审计失败自动回滚并导出热更新索引 |
| `multirate/layout.py` | `FIELDS`, `native_vector`, `window_slot`, `WrenchCoverage` | `25` 维原生状态通道布局与 100 Hz 时间槽打包工具 |
| `multirate/packet.py` | `matches_active`, `packet_action` | 10 Hz 原生观测包有效性校验与动作解码 |

### 2.2 实时系统、安全与可视化模块（`src/omi_hil_rl/a_insertion/`）

| 文件路径 | 职责说明 |
| :--- | :--- |
| `actor.py` | **策略执行前端**（唯一拥有运动发布权与 SpacePilot 独占权）。负责资格门校验、加载策略、10 Hz 闭环推理、回合间热更新检查点、人工接管切换、夹爪控制与超时/过期保护 |
| `observer.py` | **三路观测与状态服务**（默认提供 Web UI 与 HTTP API）。融合双目/腕部/触觉/200 Hz 关节反馈，实时计算 `A` 系外力（含关节摩擦补偿）、组装 10 Hz `native_packet`、管理回合录包与 `T_E_A` 重估 |
| `execution.py` | `ExecutionGate`、`EpisodePermit`、`verify_execution_qualification`、`validate_actor_descendant`：控制权归属状态机、单批回合许可校验与派生权重血缘验证 |
| `force.py` | 关节外力矩到 `A` 系六维力/力矩映射、雅可比条件数与残差检查、摩擦补偿与 `tare` 清零 |
| `observation_wire.py` | ROS 2 二进制观测包编解码 |
| `companion_dashboard.py` | 只读伴随状态看板服务（聚合观测端、GPU Worker 与执行前端实时状态，提供网页监控） |
| `networks.py` | 标准 `ResNet18` 视觉骨干实现 |
| `timing.py` | `check_host_timing`：主机时钟、相机时间戳与控制反馈新鲜度硬校验 |
| `config.py` / `contracts.py` | 系统配置对象、契约指纹（`fingerprint`）与动作编解码器 `ActionCodec` |
| `audit.py` / `dataset_tools.py` | 离线数据完整性审计、回放评测与数据集整理工具 |

### 2.3 启动脚本、配置与单元测试

| 文件路径 | 职责说明 |
| :--- | :--- |
| `scripts/train_stereo_tacformer.py` | 独立无外部依赖的底座训练入口（直接读取标准 `native_episode.npz` 回合目录） |
| `scripts/a_insertion_collect.sh` | 统一命令行入口（支持 `online` / `observe` / `policy` / `shadow` / `audit` / `preview` / `replay` / `reexport` 等子命令） |
| `scripts/insertion_v2_teleop.sh` | 底层机械臂接收端（`receiver`）与 3D 鼠标遥操作入口 |
| `scripts/env_ros.sh` | ROS 2 Jazzy 与本地控制工作空间环境加载脚本 |
| `configs/a_insertion_spacepilot_v1.json` | SpacePilot PRO 物理按键映射定义 |
| `tests/a_insertion/test_stereo_tacformer.py` | `StereoTacFormer` 全套单测（冻结 BN、极线视差响应、因果性、模态丢弃、流式与批处理一致性、无因果混淆泄漏、RLPD 导出与热加载） |
| `tests/a_insertion/test_stereo_spatial_rlpd.py` | 在线残差 RLPD、安全审计、血缘校验与运行期安全护盾单测 |

---

## 3. 多模态输入输出契约

系统采用严格的数据契约 `SCHEMA = "omi-a-multirate-bc-v1"`，确保训练、离线评测与真机在线推理输入完全同构：

### 3.1 单步观测输入（每 `100 ms` 一个 Tick）

| 模态 | 张量形状与类型 | 语义说明 |
| :--- | :--- | :--- |
| **三视角 RGB (`rgb`)** | `(3, 3, 128, 128)`, `uint8` | 通道顺序固定为 `['wrist', 'head_left', 'head_right']`，已经过标定投影裁剪（`profile_sha256` 强绑定） |
| **原生高频状态 (`state`)** | `(10, 25)`, `float32` | 过去 `100 ms` 内 `10` 个 `100 Hz` 子槽位（每 `10 ms` 一槽）；配合布尔掩码 `state_mask (10, 25)` |
| **双指空间触觉 (`touch`)** | `(3, 2, 5, 16, 24)`, `float32` | 过去 `100 ms` 内 `3` 个时间子区间 × `2` 根手指 × `5` 通道 × `16×24` 空间网格；配合掩码 `touch_mask (3, 2, 5)` |
| **时间戳 (`anchors` / `camera_ns`)** | `int64` (纳秒) | 单调递增，步长 `PERIOD_NS = 100_000_000`；断帧超过 `50 ms` 时流式缓存自动 `reset()` |

#### `state` 的 25 维通道定义与防因果混淆约束

`layout.py` 中 25 维状态依次为：
- `0..5`：`wrench_a`（A 系下六维力与力矩 `[Fx, Fy, Fz, Tx, Ty, Tz]`，单位 `N` / `N·m`；其中 `-Fz > 0` 表示沿插入轴向受阻）
- `6..11`：`twist_a`（A 系瞬时速度）
- `12..17`：`tracking_error_a`（控制器跟踪误差）
- `18..23`：`previous_action_a`（上一帧动作）
- `24`：`force_trusted`（力传感器可信标记 `0/1`）

> **关键设计约束**：`StereoTacFormerPolicy` 严格仅提取 **`WRENCH_COLS = (0, 1, 2, 3, 4, 5, 24)`**（即 6 维外力/力矩 + 可信标记）进入神经网络，**完全屏蔽 `twist_a`、`tracking_error_a`、`previous_action_a`**，从架构根源杜绝模仿学习中的因果混淆（Causal Confusion）与动作复制退化。`tracking_error_a` 与 `twist_a` 仅在运行期外部安全护盾 `force_guard` 中用于检测物理卡滞。

### 3.2 动作输出与缩放

- 模型输出归一化 6 维动作 `a ∈ [-1, 1]^6`，对应 A 系增量 `[dx, dy, dz, drx, dry, drz]`；
- 物理缩放契约 `action_scale = [0.003, 0.003, 0.003, 0.008726646, 0.008726646, 0.008726646]`，即单步（`0.1 s`）满幅对应 **`3.0 mm` 平移（`30 mm/s`）** 与 **`0.5°` 旋转（`5°/s`）**；
- `actor.py` 负责将 A 系增量转换到基座坐标系后下发至 200 Hz 伺服控制器 `delta_ctrl_node`。

---

## 4. 核心策略架构：`StereoTacFormer`

实现位于 [stereo_tacformer.py](../src/omi_hil_rl/a_insertion/multirate/stereo_tacformer.py)，当前生产检查点配置如下：

```python
arch_config = {
    "d_model": 192,
    "n_head": 4,
    "n_epipolar_layers": 2,
    "n_temporal_layers": 3,
    "n_decoder_layers": 2,
    "max_hist": 20,              # 2.0s 因果滑窗 (@ 10 Hz)
    "chunk_k": 6,                # 预测未来 0.6s 连续动作块
    "dropout": 0.10,
    "with_spatial_kp": True,
    "with_stereo_fine_kp": True,
    "with_vis_bypass": True,
    "with_force_gated_vis": True,
    "temporal_ensemble_k": 0.90,
    "use_temporal_ensemble": True,
}
```

### 4.1 逐层结构详解

1. **视觉骨干与冻结归一化（`SharedResNetMapEncoder`）**
   - 头部左右双目共享同一套 ImageNet 预训练 `ResNet-18`（截断至 `layer3`），腕部使用独立 `ResNet-18`；
   - **所有 `BatchNorm2d` 层永久冻结为 `eval` 模式且关闭梯度**（`train()` 方法中强制覆写），避免不同夹持和批次分布导致推理漂移；
   - 将 `layer2 (16×16×128)` 经步长 2 卷积降采样并与 `layer3 (8×8×256)` 拼接投影至 `8×8×192`，叠加可学习 2D 空间位置编码 `pos_2d`。

2. **双目水平极线注意力（`EpipolarStereoBlock` × 2 层）与 `16×16` 亚像素立体关键点**
   - 针对校正后的双目图像，左眼特征图第 $y$ 行仅与右眼同一水平行 $y$ 全部 $W=8$ 列执行 1D Cross-Attention；
   - 注意力 logits 中加入可学习的**有符号相对水平视差偏置 `rel_disp_bias`**（覆盖 $-7 \dots +7$），并在输出端显式计算每注意力头的期望水平视差特征 $\mathbb{E}[x_L - x_R] / 7$；
   - 同时直接复用双目 `layer2` 的 `16×16` 高分辨率特征提取 32 组亚像素 `SpatialSoftmax` 关键点 $(x_L, y_L)$ 与 $(x_R, y_R)$，构造 **160 维显式立体几何向量** `[x_L, y_L, x_L - x_R, y_L - y_R, 0.5*(y_L + y_R)]`，精准编码 3D 视差深度、顺/逆时针偏转角与双目降噪竖直高度。

3. **跨视角空间交互（`CrossViewEncoderLayer`）**
   - 头部立体特征图与腕部特征图分别通过 `QueryAttentionPool`（各 4 个可学习 Query）提取空间摘要；
   - 两组 Query 加上视角类型嵌入 `view_type_emb` 后进入 `CrossViewEncoderLayer` 执行跨视角自注意力，使头部宏观 3D 几何直接引导腕部近景口沿对齐；
   - 融合多尺度亚像素 `SpatialSoftmax`（头部 `8×8×48` + `16×16` 立体关键点；腕部 `16×16×32` + `16×16×48` + `8×8×48`）后，投影为当前帧的 **`head_t (192D)`** 与 **`wrist_t (192D)`** 两个 Token。

4. **100 Hz 力觉与双指空间触觉编码器（`encode_ft_token`）**
   - **力觉分支**：对归一化 `10×7` 力觉序列及有效性掩码做 2 层纯左填充因果 1D 卷积（`ConstantPad1d((2, 0), 0)`），拼接时间均值与最新槽位输出 `64D`；
   - **触觉分支**：对每指 `5` 通道数值与 `5` 通道掩码（`10×16×24`）经轻量化 CNN + `AdaptiveAvgPool2d((2, 2))` 保留四象限空间接触分布，在 3 个时间子区间上以 `[0.2, 0.3, 0.5]` 近期加权汇聚为 `96D`；
   - 拼接后线性映射为当前帧的 **`ft_t (192D)`** Token。

5. **2.0 秒块因果多模态 Transformer（`RelativeCausalBlock` × 3 层）**
   - 将过去最多 `max_hist = 20` 帧组成长度 `3T ≤ 60` 的 Token 序列 `[head_t, wrist_t, ft_t]`，叠加模态类型嵌入 `mod_type_emb`；
   - 采用**块因果掩码**（同一时刻的 3 个模态可互相注意，但不能看未来时刻，且最大视野截断为 `max_hist`）与**可学习相对时间距离偏置 `rel_time_bias (n_head, max_hist)`**（无绝对时间步上限，支持任意时长回合）；
   - 通过 `token_valid` 支持训练期随机模态丢弃与强防惯性视觉丢弃。

6. **双路零延迟快反旁路与统一 `256D` 表征 `ctx`**
   - 除 Transformer 时序汇总 `base_ctx` 外，在特征融合处设置两条绕过长时序低通的零延迟旁路：
     - **力觉零延迟反射旁路**：`ft_delta = ft_gate(raw_ft) * ft_skip(raw_ft)`，保证重阻力瞬间毫秒级响应；
     - **力觉门控视觉零延迟旁路**：`vis_delta = vis_gate(raw_vis) * vis_skip(raw_vis) * vis_ft_gate(raw_ft)`——空载接近阶段门控全开提供无滞后的精细视觉纠偏，遭遇高阻力接触时由 `vis_ft_gate(raw_ft)` 迅速抑制视觉前推，消除“视觉前推与力觉回退冲突”；
   - 经 `LayerNorm` 输出 **`ctx (256D)`**，既输入动作解码器，也直接作为下游在线残差 RL 的冻结特征输入。

7. **ACT 式动作块解码器与训练期辅助头**
   - **解码器（`ActionChunkDecoderBlock` × 2 层）**：6 个可学习步进 Query 经 Self-Attention 协调轨迹平滑性，再对 `[h_cur (3), ctx_dec (1)]` 做 Cross-Attention，通过 `Tanh` 输出未来 `6` 步动作块 `(6, 6)`；
   - **时序集成（Temporal Ensembling）**：推理时对重叠历史动作块按指数权重 $\exp(-0.90 \cdot \text{age})$ 融合（遭遇紧急力觉刹车时自动清空历史块以零延迟响应）；
   - **训练期辅助头（推理阶段不调用，0 ms 开销）**：
     - `aux_contact_head (256 → 2)`：预测下一帧轴向阻力与接触概率；
     - `aux_align_head (256 → 4)`：预测未来 `0.6 s` 累积 `[Σdx, Σdy, Σdz, Σdry]` 位移目标，强化 `ctx` 的 3D 几何对齐表征。

8. **流式缓存与批处理严格等价（`StereoTacFormerCachedPolicy`）**
   - 维护长度为 `max_hist = 20` 的 Token 滑窗队列 `token_history`；
   - 在线每帧仅对最新一帧执行 1 次 CNN + 极线编码（$O(1)$ 视觉计算），将 20 帧 Token 拼接送入轻量因果 Transformer；
   - 离线评估函数 `predict_episode_actions()` 严格遵循与 `step()` 相同的时间戳断帧规则和 `pkt_present` 重置语义，两者数值误差 `< 1e-6`。

---

## 5. 在线残差强化学习框架：`ResidualRLPD`

实现位于 [residual_rlpd.py](../src/omi_hil_rl/a_insertion/multirate/residual_rlpd.py) 与 [residual_worker.py](../src/omi_hil_rl/a_insertion/multirate/residual_worker.py)。

### 5.1 核心机制

- **冻结底座 + 有界零初始化残差头（`ResidualActorHead`）**：
  - 冻结 `StereoTacFormerPolicy` 全部权重；
  - 残差网络接收拼接输入 `[ctx (256), base_action (6)]`，经 2 层 `256` 维 `LayerNorm + SiLU` MLP 输出残差增量 $\Delta a \in [-s, +s]$，最终动作 $a = \text{clip}(a_{\text{base}} + \Delta a, -1, 1)$；
  - 当前生产缩放边界 `residual_scale = (0.10, 0.10, 0.18, 0.06, 0.10, 0.04)`；输出层零初始化保证更新为 `0` 时严格恒等于底座策略。
- **双经验池 50/50 RLPD 采样**：
  - `demo_pool` 存放人工示范与验证通过的人工接管恢复片段；
  - `online_pool` 存放真机自主执行的成功与失败轨迹（超长失败轨迹按 `max_failure_tail_steps=60` 截尾）；
  - 每步按 `demo_fraction=0.5` 等比混合采样，采用 `n_step=8` 多步回报（`gamma=0.99`）。
- **抗高估与抗漂移正则化体系**：
  - **4× LayerNorm Critic 集成 + LCB 保守策略优化**：策略最大化 $Q_{\text{mean}} - \beta \cdot Q_{\text{std}}$（`actor_q_lcb_beta=0.50`），并通过 `actor_q_norm_cap=1.50` 限制 Q 值尺度增长；
  - **双池距离感知 CQL**：同时对 `demo_pool`（`cql_weight=0.45`）和 `online_pool`（`cql_online_weight=0.50`）施加 OOD 动作惩罚；
  - **物理柔顺奖励塑形（`compute_step_smoothness_cost`）**：终局成功奖励 `+10.0`、失败 `-0.5`、步长惩罚 `-0.025`，叠加连续无阈值的侧向力/轴向顶死力/力矩/多余旋转/动作抖动惩罚（单步上限 `smoothness_clip=0.22`，保证终局成功占绝对主导）；
  - **冻结锚点信任域（`anchor_l2_weight=0.45`）+ Polyak EMA Actor（`actor_ema_tau=0.025`）+ 在线学习率衰减**：预热验收后快照冻结 `anchor_actor`，持续约束长期在线更新不偏离安全工作点；
  - **物理方向保护项**：`retreat_preserve_weight=5.0`（禁止在底座回退时反向正推）、`latch_preserve_max_n=6.2`（保护正常卡扣推进不被反转为负）、`high_force_soft_weight=1.45`（`> 7.2 N` 柔顺降推）、有界空载推进微调（`forward_speed_cap_dz=0.038`）。

### 5.2 发布前 6 项安全审计与自动回滚

`ResidualRLPDWorker` 每完成一轮回合更新后，在发布新快照前自动调用 `learner.audit_actor_safety()`，全部通过才原子写入 `residual_actor_XXXXXXXX.pt` 与 `latest_actor.json`，任一项失败则**自动回滚至上一个通过审计的安全权重**：
1. 残差 L2 均值与 P95 幅度门限；
2. 底座前进态总 Z 速度保持率（`forward_pass_rate`）；
3. 底座回退态总 Z 速度保持率（`retreat_pass_rate`）；
4. 低阻力口前段不发生反向刹车（`mouth_mean_delta_z` / `mouth_rev_rate`）；
5. 正常卡扣段（`4.5–6.5 N`）不发生反转退缩（`latch_mean_delta_z` / `latch_rev_rate`）；
6. 高速/歪斜接近段不出现异常加速（`fast_mean_delta_z` / `fast_p95_delta_z`）及锚点漂移上限（`anchor_drift_l2 <= 0.045`）。

`actor.py` 在回合间隙通过 `validate_stereo_descendant()` 校验 `base_checkpoint_sha256`、`profile_sha256`、`timing_sha256`、`action_scale` 与文件 SHA256 一致后自动热重载，**绝不在运动回合中途切换权重**。

---

## 6. 运行期安全保护、人工接管与控制接口

### 6.1 `force_guard` 与 `anti_stall`（位于 `StereoTacFormerCachedPolicy.step()`）

通过 `actor.py` 的 `--force-guard --anti-stall` 启用：
- **自适应空载偏置估计**：利用空载帧在线平滑跟踪 `fz_free_bias`，计算相对轴向阻力 `rel_jam_guard`，并结合双指触觉差分滑移（`tc_diff > 0.12`）与跟踪弯曲误差（`tey_mm > 3.8 mm`）合成有效阻力 `eff_jam_guard`；
- **分段力觉保护**：
  - 软限区间（`soft_n = 7.0 N` 至 `stop_n = 8.8 N`）：平滑衰减前进速度与旋转幅度，并清空时序集成历史块实现零延迟制动；
  - 硬限回退（`eff_jam_guard >= 8.8 N`）：未深插时立即按弹簧跟踪误差与超限力值输出强制负向回退（`retreat_z`），同时旋转归零；若已确认深入笼口（`incage_slide_mm >= 16 mm`），则进入停驻保护而非猛抽退出；
  - 入槽旋转抑制：检测到滑入笼口后逐步衰减 `rx/ry/rz` 旋转量（最多衰减 85%），防止槽内别死；
  - 空载滞回解锁：检测到纯力传感器零点滞回（触觉无变化、无跟踪误差却显示轻度负力）且卡住超过 `0.8 s` 时温和解锁；
- **防停滞微扰（`anti_stall`）**：在未深入笼口、力值小于 `4.5 N` 且策略连续 `8` 帧输出幅值小于 `0.14` 时，叠加平滑小幅 OU + 周期探寻微扰（受轴向阻力高斯衰减）。

### 6.2 资格门禁与硬件安全红线

- **强制许可与资格校验（`execution.py`）**：`actor.py --execute` 启动时必须提供 `qualification_*.json` 与 `permit_*.json`，强制校验证书 schema、系统契约指纹、`profile_sha256`、`timing_profile_sha256`、`checkpoint_sha256`、`physical_start_only: true`、`assistant_start_authorized: false` 与最大许可回合数；
- **实时超时保护（`actor.py`）**：单帧推理+保护耗时超过 `100 ms` 立即丢弃并发布零动作；观测包年龄超过 `200 ms` 自动触发 `stale_observation_stops` 发布零动作停机；
- **SpacePilot PRO 实体按键（[a_insertion_spacepilot_v1.json](../configs/a_insertion_spacepilot_v1.json)）**：

| 实体按键 | 按键码 | 功能 |
| :--- | :---: | :--- |
| **数字 1** | `315` | 启动自主回合（唯一合法启动入口） |
| **数字 2** | `65538` | 确认无接触：视觉重估 `A` 点（`T_E_A`）并清零力偏 |
| **Menu（按住）** | `311` | **最高优先级人工接管**（随时抢占控制权，接管片段自动标记为人工示范） |
| **ALT** | `308` | 标记成功并结束回合 |
| **Ctrl** | `307` | 提前结束回合（非成功 / 人工中止） |
| **ALT 对称键** | `314` | 回合外返回主 Home 位 |
| **Menu 对称键** | `65539` | 回合外返回备用 Home 位（退开起点） |
| **Esc 对称键 / Ctrl 对称键** | `304` / `305` | 夹爪闭合 / 张开 |

---

## 7. 运行环境、当前产物与启动流程

### 7.1 双 Python 环境划分

项目区分两套虚拟环境（请勿混用）：
- **CPU / ROS 2 / 实时控制与测试环境**：`.venv/bin/python`（用于 `observer`、`actor`、`companion_dashboard`、单测、轻量脚本）；
- **GPU 训练与在线 RL Worker 环境**：`local/cuda-env/bin/python（或本地 CUDA Python 环境）`（支持 PyTorch CUDA / BF16，用于离线底座训练、离线评估与 `residual_worker`）。

ROS 2 公共通信环境变量（由 `scripts/env_ros.sh` 及采集脚本配置）：
```bash
source scripts/env_ros.sh
export PYTHONPATH="<PROJECT_ROOT>/src:<PROJECT_ROOT>:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=115
export ROS_LOCALHOST_ONLY=0
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
```

### 7.2 当前生产模型与启动脚本路径

- **冻结底座权重（`StereoTacFormerPolicy`）**：
  `models/stereo_tacformer_base.pt`
- **在线残差初始快照与 Worker 目录**：
  `models/`
  （当前生产在线残差快照 `models/residual_actor.pt`，热更新索引 `models/latest_actor.json`）
- **标准启动脚本目录**：
  `scripts/launch/`
  - `run_observer.sh`：启动观测服务、缺失传感器节点与 `ros2 bag`（Web `http://127.0.0.1:8791`）
  - `run_residual_worker.sh`：启动 GPU 后台在线残差学习进程
  - `run_policy.sh`：启动策略执行前端（CPU 推理 + `--anti-stall --force-guard` + SpacePilot + 夹爪）
  - `run_dashboard.sh`：启动只读伴随看板（Web `http://127.0.0.1:8792/`）
- **底层左臂 200 Hz 接收端启动命令**：
  `bash scripts/launch/run_receiver.sh`

### 7.3 标准实机启动与关闭顺序

> **注意**：`a_insertion_collect.sh online` 要求 `--output` 目录尚未存在。每次开启新会话时需指定新的会话目录，并在观测端生成 `run.json` 后按 `run_id` 与检查点 SHA256 生成对应的 `permit_*.json` 与 `qualification_*.json`。

1. **启动机械臂驱动**：运行 `bash scripts/insertion_v2_teleop.sh receiver`，确认输出 `targets_enabled: true` 且 `state.err == 0`；
2. **启动观测与传感器**：运行观测启动脚本（带 `--start-sensors --physical-start-only --native-packets`），等待 `<run_dir>/status.json` 中 `capture_ready: true`、`raw_recording.alive: true`、`tactile_valid_channels: [5, 5]`、`errors: []`；
3. **签发本会话许可与资格文件**：校验 `<run_dir>/run.json` 中的 `run_id`、`profile_sha256`、`timing_profile.sha256` 与检查点 SHA256，调用 `verify_execution_qualification()` 验证通过；
4. **启动 GPU Worker、策略前端与伴随看板**：分别启动 `residual_worker`、`actor` 与 `companion_dashboard`，核对 `actor` 日志无报错且 `status.json` 中 `sender_connected: true`；
5. **上机操作**：夹稳光模块后按一次实体 **`2`** 重估 A 点并清零，再按 **`1`** 启动；
6. **优雅关闭顺序**：按 **策略前端 → GPU Worker → 看板 → 观测器与 `ros2 bag`（发 `SIGINT`/`SIGTERM` 确保 MCAP 元数据刷盘）→ 机械臂驱动** 的逆序关闭。

---

## 8. 调试、验证与二次开发指南

### 8.1 运行单元测试（无需连接机器人）

```bash
PYTHONPATH=<PROJECT_ROOT>/src:<PROJECT_ROOT> \
  .venv/bin/pytest -q \
  tests/a_insertion/test_stereo_tacformer.py \
  tests/a_insertion/test_stereo_spatial_rlpd.py
```

测试覆盖：冻结 BN 检查、极线水平视差响应、严格因果性、随机模态丢弃、跨断帧与超滑窗流式/批处理一致性（`< 1e-5`）、禁止通道零泄漏校验、RLPD 入库/审计/导出/热加载闭环与安全护盾逻辑。

### 8.2 离线回放推理与流式一致性调试

无需连接硬件，可直接用本地已保存的 `native_episode.npz` 复现策略输出与 CPU 延迟：

```python
import time, numpy as np, torch
from omi_hil_rl.a_insertion.multirate.model import CachedPolicy
from omi_hil_rl.a_insertion.multirate.residual_worker import _load_native_npz

torch.set_num_threads(3)
ckpt = "models/residual_actor.pt"
policy = CachedPolicy.load(ckpt, device="cpu")  # 自动识别 stereo_tacformer_v1 并加载残差头
ep, meta = _load_native_npz("/path/to/episodes/<ep_id>/native_episode.npz")

# 1) 离线整回合快速评估（含 256D 隐状态与最终 6 轴动作）
latents, batch_actions = policy.predict_episode_actions(ep, batch_size=32)

# 2) 逐帧流式步进（与真机完全等价，可开启 force_guard / anti_stall 单独排查）
policy.reset()
stream_actions, lat_ms = [], []
for t in range(len(ep["rgb"])):
    anc = int(ep["anchors"][t])
    t0 = time.perf_counter()
    act = policy.step(
        "debug", anc, [anc] * 3,
        ep["rgb"][t], ep["state"][t], ep["state_count"][t] > 0,
        ep["touch"][t], ep["touch_count"][t] > 0,
    )
    lat_ms.append((time.perf_counter() - t0) * 1000.0)
    stream_actions.append(act)

print("max |stream - batch|:", np.max(np.abs(np.asarray(stream_actions) - batch_actions)))
print("CPU p50 ms:", np.median(lat_ms[5:]))
```

### 8.3 只读影子模式调试（Shadow Mode）

在连接相机与机器人反馈但不授权下发运动指令的场景下，可用只读影子模式验证观测链路与推理延迟：
```bash
bash scripts/a_insertion_collect.sh shadow \
  --multirate-bc \
  --run <run_dir> \
  --checkpoint <checkpoint.pt> \
  --output <run_dir>/trials/shadow_debug_01 \
  --device cpu
```

### 8.4 常见故障排查

| 现象 | 排查位置与处理方式 |
| :--- | :--- |
| `actor` 拒绝启动，提示 qualification / checkpoint / timing mismatch | 检查 `qualification_*.json` 中的 `contract`、`profile_sha256`、`timing_profile_sha256`、`checkpoint_sha256` 与 `permit_*.json` 中的 `run_id` 是否与当前 `<run_dir>/run.json` 严格一致 |
| 观测端 `ready: false` 提示重估 A 点 | 夹爪闭合后按实体按键 `2`，等待视觉重估与 `tare` 完成 |
| 本地脚本请求 `http://127.0.0.1:8791` 返回 `502` | 系统环境变量存在 `http_proxy`；在 Python 中使用 `urllib.request.ProxyHandler({})` 或 `curl --noproxy '*'` 绕过代理 |
| 停止采集脚本后 `observer` 或 `ros2 bag` 仍在后台 | 脚本使用 `setsid` 启动子进程组；用 `ps -ef` 定位精确 PID 后发送 `kill -INT` / `kill -TERM` 优雅退出 |
| 头部双目图像长时间运行后异常 | 单独重启 `attention_insertion.vision.head_stereo_node --exposure 2500 --brightness 0` 即可，无需断开机械臂与其余传感器 |
| 在线 `residual_worker` 未更新权重 | 查看 `<worker_dir>/status.json` 中的 `last_safety_audit`、`rollback_count` 与 `skipped_episodes` 字段定位被拒原因 |

### 8.5 二次开发切入点

1. **扩展策略输入（例如加入目标槽位 Prompt / 额外条件 Token）**：
   - 修改 [stereo_tacformer.py](../src/omi_hil_rl/a_insertion/multirate/stereo_tacformer.py) 中 `StereoTacFormerPolicy`：新增配置开关并在 `forward_sequence_tokens()` 的每帧 Token 序列中追加条件 Token（或向 `ctx` 注入），同时在 `StereoTacFormerCachedPolicy.load()` 透传该配置键以保持已有检查点兼容。
2. **自定义底座训练逻辑与损失函数**：
   - 使用 `StereoTacFormerPolicy` 训练时，核心前向入口为 `pred_chunk, ctx, aux_contact = model.forward_window(rgb_norm, st_aug, sm, tc, tm, token_valid=tok_valid, decode_last_only=False)`（其中输入窗口长度 `T = 20`，`rgb_norm` 需按双目一致随机平移与亮度/对比度增强处理），并可通过 `model.aux_align_head(ctx)` 计算未来 `0.6 s` 累积位移辅助监督；训练完成后统一调用 `save_stereo_tacformer_checkpoint()` 写入标准检查点格式。
3. **调整在线 RLPD 奖励、正则与安全审计门限**：
   - 所有超参集中在 `ResidualRLPDConfig`（[residual_rlpd.py](../src/omi_hil_rl/a_insertion/multirate/residual_rlpd.py)），对应 CLI 参数在 [residual_worker.py](../src/omi_hil_rl/a_insertion/multirate/residual_worker.py) 解析；修改后建议先通过离线回放与多步压力更新验证 `audit_actor_safety()` 全部通过再上线。
4. **调整运行期安全护盾阈值**：
   - `force_guard_soft_n`、`force_guard_stop_n`、`force_guard_slip_thresh`、`anti_stall_*` 等参数定义在 `StereoTacFormerCachedPolicy.__init__()` 中，逻辑集中在 `step()` 后半段，修改后请运行 `tests/a_insertion/test_stereo_tacformer.py` 回归校验。
5. **扩展自动完成判定或高层语义状态上报**：
   - 直接读取 `StereoTacFormerCachedPolicy.step()` 中已实时计算的 `ctx (256D)`、`rel_jam_guard`、`tc_diff`、`self._incage_slide_mm`、`self.force_guard_retreat_ticks` 等状态量，即可在 `actor.py` 中外挂轻量分类头或发布结构化任务状态事件。
