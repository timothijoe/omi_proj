# 统一工程迁移交接 · `omi-unified-2026-12-17-r1`

## 已完成并纳入当前工作区

- 以 OMI 真机强化学习工程为基底建立独立 `/home/linux/dec_ws/omi_proj`。
- 接入 `/home/linux/Downloads/test1/stereo_tacformer_release.tar.gz` 的 StereoTacFormer、Residual RLPD、观测、数据记录、ROS 适配、SDK 适配和安全资格代码。
- 保留旧 OMI SDK 入口，并把私有模型、标定、profile、运行数据和仿真资产放在 Git 忽略的本机目录。
- 建立 Flow Matching + RL 插件、训练入口、局部插接环境和 GRPO 入口。当前验证范围仍是仿真。
- 建立双相机 URDF 预插接环境和 OMI 视觉 SAC 兼容入口。
- 建立等效接触插入环境、接触资产挂载、规则教师、逐物理步接触采样以及插入/回撤验证入口。
- 将 Isaac RPC、初始位姿、socket 随机化、异步回合写入和规则教师等共享基础模块放入 `omi_hil_rl`，当前 Python 源码和测试不再导入 `omi_shapeforge`。
- 接入真机数据采集、native packet、`native_episode.npz`、离线审计、回放、数据准备和检查点资格验证入口。
- 增加 ShapeForge 迁移清单、local 资源依赖说明、仿真运行说明和本机试用版记录。

## 尚未完成

### 真机环境

- 没有 ROS 2 Jazzy。
- 没有控制器消息 overlay。
- 没有 SDK00040800 厂商文件。旧版 `Arm_control` SDK 已保留。
- 缺少 `contact_frame.json`、`module_marker.json`、`head_translation.json`、`outline.json`。
- 缺少 profile 绑定的腕部和头部相机标定文件。
- 尚未连接真实机器人、相机或触觉传感器。
- 尚未完成真机数据采集、真机策略影子运行或真机执行验收。

### ShapeForge

- Isaac worker、完整 Isaac 场景端和完整 worker/learner 运行闭环尚未在统一工程验收。
- ShapeForge 的感知与几何研究脚本尚未全部迁移。来源目录仍有 190 个 perception 脚本和 92 个 simulation 脚本。
- ShapeForge 的全部 784 篇过程文档没有复制到统一工程，只保留当前架构、迁移和运行所需的精简文档。
- 其他一次性资产生成、视频整理、历史评估和候选几何脚本尚未归位。

### 数据和训练

- 当前没有确认可直接用于 StereoTacFormer 新训练的真实 `native_episode.npz` 数据集。
- 旧的 OMI `rl_training` 和 `rl_episodes` 只保留作历史复现和续训资源，没有自动并入新的 StereoTacFormer 训练集。
- Flow Matching + RL 尚未通过真机验证。
- 当前仿真训练 smoke 只验证入口、张量和检查点流程，不能作为训练效果结论。

### 验证边界

- 受限执行环境禁止本机 socket bind，因此 HTTP 看板和 HTTP 查看器用例没有完成。
- 当前通过的测试没有覆盖 ROS 节点启动、厂商 SDK 动态库加载或真实硬件动作。
- 接触仿真使用等效接触资产，机器人自碰撞、真实夹持和现场接触参数尚未验收。

## 当前建议顺序

1. 先补齐 ROS、控制器 overlay、SDK 和经过哈希绑定的 profile/标定文件。
2. 只读启动采集入口，验证相机、反馈、触觉、时间戳和 raw bag，再开始真实回合。
3. 用审计入口确认回合完整、动作 receipt、终止帧和 calibration/timing 一致。
4. 形成新的真实 `native_episode.npz` 数据集后，再单独启动 StereoTacFormer 离线训练。
5. 设备到位后再迁移和验收 Isaac、感知工具及其他 ShapeForge 历史实验。

上述顺序不改变已验证的 OMI 真机策略代码，也不把仿真验证扩展为真机结论。
