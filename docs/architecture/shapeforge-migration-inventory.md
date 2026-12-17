# ShapeForge 迁移清单

ShapeForge 是一条包含仿真、感知、数据处理、训练和实验工具的研究线。它的迁移规模明显大于单个策略插件。本清单区分可复用的主链路和一次性研究产物，避免把原目录整体搬入后仍形成两个并列工程。

## 来源规模

截至 2026-12-17，对当前本地 `omi_shapeforge` 副本的只读盘点得到：

- `src/omi_shapeforge/sim/` 下有 49 个 Python 模块。
- `scripts/perception/` 下有 190 个脚本。
- `scripts/simulation/` 下有 92 个脚本。
- `docs/` 下有 784 篇 Markdown 文档。

这些数目反映目录规模，不代表所有文件都应当迁移。大量 perception 和 simulation 脚本服务于已完成的诊断、单次拟合、可视化或历史实验。源目录继续保留完整历史和本机结果。

## 当前统一工程中的 ShapeForge 主链路

| 功能 | 当前路径 | 状态 |
| --- | --- | --- |
| Flow Matching 三轴局部插接环境 | `src/omi_hil_rl/sim/flow_insertion/` | 核心 scene/env/pose/waypoint 代码已迁入，离线场景与教师回合测试通过。资产位于 Git 忽略的 `local/sim/flow_insertion/runtime/`。 |
| Flow Matching、Q 引导与 GRPO 训练 | `src/omi_hil_rl/training/flow_matching.py`、`flow_grpo.py`、`scripts/sim/` | 入口已接入，完成过缩小训练烟测。该策略保持仿真验证范围。 |
| URDF 双相机预插接环境 | `src/omi_hil_rl/sim/insertion/`、`src/omi_hil_rl/training/shapeforge_config.py` | 视觉观测和现有 SAC 入口已接入，场景资产位于 `local/sim/insertion/`。 |
| 接触插入仿真与规则教师 | `src/omi_hil_rl/sim/insertion/contact_*.py`、`scripts/sim/` | 等效接触资产已挂载到 URDF 场景，完成单步 smoke 和三个 seed 的插入/回撤验证。 |
| BC、接管式 SAC、接触训练和数据回放 | `src/omi_hil_rl/training/shapeforge_*.py`、`contact_*`、`transition_replay.py` | 相关代码保留在 OMI 包名下，核心契约及接触研究回归通过。 |
| 层级插接、重试和干预 | `src/omi_hil_rl/training/hierarchical_insertion/` | 已有路径条件策略、随机化、intervention、retry 和 policy 组件。其 Isaac worker/场景端的完整运行链路尚未整体迁入验收。 |
| Isaac 本地 RPC 和共享仿真工具 | `src/omi_hil_rl/sim/isaac_ipc.py`、`initial_pose.py`、`socket_pose.py`、`async_episode_spool.py`、`rule_teacher.py` | 基础工具已放入统一 Python 包，训练代码已改用工程内导入。Isaac 整体场景和 worker 仍待迁移。 |

截至当前，`src/`、`scripts/` 和 `tests/` 中没有 Python 代码再导入 `omi_shapeforge` 包。ShapeForge 算法名、兼容模块名和历史数据合同仍保留，便于识别来源和读取现有实验。

## 尚未归位的主要工作

### 感知和几何实验

190 个 perception 脚本覆盖双目/腕部图像检查、插座与模块几何拟合、点云/网格、关键点标注、数据集生成、可视化和学习原型。当前 OMI 已有 `attention_insertion/` 相机与几何接口，但 ShapeForge 这批脚本还未系统筛选迁入。

后续先按可复用的数据流归并为标注/几何、数据集校验、训练、推理/评估和查看工具，再逐个迁入有当前用途且有测试的模块。依赖旧照片、标签、浏览器状态、模型或运行产物的单次脚本保留在来源目录及其历史文档。

### 其他仿真和 Isaac 实验

92 个 simulation 脚本除了已迁入的 Flow、URDF 视觉和等效接触插入，还包含 Isaac 场景/worker、网格资产修复、复杂初始位姿、在线恢复、脚本示范、多因素评估与大量视频整理。当前只把通用运行入口和可重建的关键功能列入后续主线，单次视频拼接、历史评估参数与候选场景构造工具暂留原处。

完整 Isaac 迁移前需核对 worker 与 learner 的 RPC、场景/资产来源、reset 随机化、episode 记录、复现实验协议和原始测试。现有 Isaac learner/client 或孤立模块通过单元测试，不能代表完整 Isaac 任务在 OMI 工程中可运行。

### 文档、数据和资产

784 篇 ShapeForge Markdown 文档包含大量过程记录、交接和重复版本。当前工程保留统一架构/迁移记录，并仅按功能迁移需要建立简明运行说明。原始文档与实验结果留在 ShapeForge 来源目录，后续按稳定能力建立索引，不批量复制全部历史文档。

原始图像、标注、训练/评估回合、模型、相机标定、网格候选和 Isaac 结果继续在 GitHub 之外。已有 `local/` 中的 Flow/接触资产是本机运行资源，不是公开仓库内容。

## 当前晚间试用版范围

试用版本标签和离线检查范围见[2026-12-17 初始试用版本记录](../releases/2026-12-17-initial-test-build.md)。数据采集与审计先行，仿真算法、Isaac、感知工具和历史研究脚本继续按上表逐步归位，不把尚未核验的整条链路标记为完成。
