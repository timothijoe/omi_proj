# 独立 OMI 工作区迁移记录 · 2026-12-17

## 目标工作树

- 项目根为 `/home/linux/dec_ws/omi_proj`。
- Git 基线为 `7c5cc81`，保留 OMI 原分支历史。
- 来源 OMI 为 `/home/linux/omi_folder/omi_proj@7c5cc81`。
- 来源 OMI 工作树有 18 项未提交/未跟踪改动，已保留在独立副本。
- `local/` 已从来源资源复制为当前项目的独立目录，约 1.7 GiB，包含原 SDK、资产、模型和历史实验资源。来源链接记录在忽略 Git 的 `runs/local-source-link`。
- 旧版 OpticalModule_PU `Arm_control` SDK 已随私有资源复制到当前 `local/vendor/`。

## 已迁入 StereoTacFormer 发布包源码

- 发布包来自 `/home/linux/Downloads/test1/stereo_tacformer_release.tar.gz`。
- 发布包 SHA-256 为 `6a2694d06ae025116f23290aaa7d799e141a1de87c3bdc9517c49cd351002e6f`。
- 从包中接入 `src/omi_hil_rl/a_insertion/` 新增真机插接/观测、策略执行、多速率模型和 Residual RLPD 实现。
- 接入 `attention_insertion/` 相机、几何、传感器接口与测试源码，新增的同名路径逐文件与归档字节一致。
- 接入 `ros2/arm_delta_cmd` 的 SDK04 适配实现、SDK 反馈接口和启动脚本差异。SDK04 厂商二进制需要单独恢复。
- 用户已确认 StereoTacFormer 的来源就是上述 release 压缩包。统一工程基底来自 OMI 独立副本，StereoTacFormer 实现和 OMI 衔接按该 release 接入。
- 将发布包完整技术文档保存为 `docs/stereo_tacformer_dev_guide.md`，并将快速入口保存为 `STEREOTACFORMER.md`。
- `models/` 与 `configs/runtime/` 已恢复到本机 OMI 根目录。它们被 `.gitignore` 排除。
- 底座模型、残差模型、profile 与 timing profile 均匹配 `models/latest_actor.json` 中的 SHA-256 绑定。
- 对与 OMI 已有训练文件同名且不同的模块，以共同祖先 `963a7c2` 进行三方合并。保留 OMI 的 `bc_axis_weights` 与 scripted-dataset 参数，并接入 StereoTacFormer 所需的 `bc_anchor_weight` 和 RLPD `agent_class`。
- 算法入口保留旧的 `a_insertion.multirate` 和 `training.flow_*` 模块路径。新增 `omi_hil_rl.policies` 懒加载插件目录及机器可读 `plugin.json`，明确每个策略的验证范围。
- 保留 `omi_hil_rl` 包名、ROS 包名和现有控制/数据格式。包元数据包含策略入口与几何配置。

## 私有资源与验证边界

- 原始真机数据、现场标定、SDK 和权重不进入 GitHub。现场 profile 指向的标定恢复仍需按现有哈希完成。
- StereoTacFormer 来源版本记为真机已验证，由用户提供的项目历史确认。当前副本的验证覆盖离线软件检查。
- Flow Matching + RL 的现有验证来自仿真。ShapeForge 插接环境、训练脚本及实验结果待迁入这份 OMI 工作树。
- 两个插件保有各自的输入和动作协议，实机/仿真转换接口留待后续迁移阶段实现。

## 检查结果

- `available_plugins()` 同时发现两个插件，元数据分别报告 `simulation_only` 和 `real_robot_validated`。
- 合并后修复了 OMI 默认手柄输入、回位按钮状态兼容与周期线程让出执行时间的回归。相关测试共 157 项通过、4 项因依赖条件跳过。
- 最终全量回归合计 1170 项通过、56 项跳过，另有 6 项子测试通过。普通沙箱内运行 1164 项，另 6 项本机 HTTP/socket 测试在获得本机网络权限后全部通过。HTTP 测试使用 `NO_PROXY=127.0.0.1,localhost`，避免代理干扰。`test_auto_follows_a_regrasp` 产生两条 NumPy 空切片相关警告。完整日志位于忽略 Git 的 `runs/migration-full-tests-final.log` 和 `runs/migration-local-server-tests-final.log`。
- StereoTacFormer 底座和残差检查点分别完成 25 帧离线推理，输出均为有限六维动作。权重、profile 与 timing SHA-256 检查通过。
- 项目具有自己的 `.venv`。当前借用 `/data/shapeforge/runtime/envs/omi_sim_train/lib/python3.12/site-packages` 的已安装依赖，项目源码导入解析到当前独立目录。`pip check` 通过。
- 原 OMI 工作树已有部分仿真测试导入 `omi_shapeforge`。本轮全量回归通过临时 `PYTHONPATH=/home/linux/dec_ws/omi_shapeforge/src` 提供该依赖。后续仿真迁移需将这部分依赖纳入统一工程。
- 新启动脚本默认使用当前项目 `.venv/bin/python`，GPU 环境可通过 `CUDA_PYTHON` 指定。ROS 环境优先加载 `robot_controller.sh build` 实际生成的 overlay，并兼容原消息工作区路径。SDK04 路径支持 `OMI_SDK04_DIR`。
- wheel 构建、两个插件从 wheel 内容导入、全部静态网页/脚本与几何 JSON 打包检查通过，私有资源受 Git 忽略并排除在 wheel 内容之外。

## 真机准备状态

只读文件与软件预检入口为以下命令。检查结果同时保存在本机 `runs/migration-real-preflight.json`。

```bash
cd /home/linux/dec_ws/omi_proj
.venv/bin/python scripts/preflight_real.py
```

当前预检确认两个模型可加载，旧 `Arm_control` SDK 文件完整。仍需补齐 ROS 2 Jazzy、控制器消息 overlay、SDK00040800 厂商文件，以及 profile 绑定的四份几何文件、腕部与头部相机标定。预检因此返回状态码 1。

发布包的真机验证经历来自项目所有者提供的历史。当前独立副本已完成的软件检查范围记录在本页，迁移后真机执行待设备到位。

## 后续迁移进展

- 已迁移 Flow Matching 的三轴局部插接环境、场景构造器和角度控制模块至 `src/omi_hil_rl/sim/flow_insertion/`。`scripts/sim/smoke_flow_insertion.py` 可不添加 ShapeForge 源码路径而从本工程生成场景、reset、读 15 维观测并执行一步动作。
- 已迁移 Flow Matching 行为克隆/Q 引导训练与 Flow-GRPO 入口至 `scripts/sim/run_flow_insertion.py` 和 `scripts/sim/run_flow_grpo.py`。缩减到 1 条示范、1 次 IL 更新、1 个在线 RL 回合及 1 次更新的训练 smoke 能完整生成 IL/RL 权重与评估结果。该 smoke 的每个策略各评估 1 回合，均未成功，不能用来判断训练效果。
- 复制必要仿真资源到 Git 忽略的 `local/sim/flow_insertion/runtime/`，共约 35.6 MB。场景构造输出含输入清单及生成 MJCF 的 SHA-256。没有复制训练数据、策略权重或运行结果。
- `tests/sim/test_flow_insertion.py` 三项通过，覆盖 seeded reset、有效动作、专家策略完成接触插入、角度环境与 waypoint 包装器。另有 `tests/test_flow_grpo.py` 与插件发现测试共七项通过。
- 本机缩小版训练运行完成一条专家示范、一次 IL 更新、一次在线 Q 引导更新及一次 Flow-GRPO 更新，并分别生成和重载检查点。两次各自单回合的 smoke 评估都为 `0/1` 成功，只验证入口和张量/检查点流程，不构成训练效果结论。
- Flow Matching 插件元数据已记录当前默认仿真的 15 维观测、3 轴动作、可选 6 轴角度环境与新训练入口。策略范围仍为 simulation-only。
- 已迁入双相机 URDF 预插接场景构造器与视觉观测环境。机器人及光模块网格归档在 Git 忽略的 `local/sim/insertion/robot_urdf_mvp_20261120T090059Z/scene/`，175 个 MJCF 网格引用全部改为当前工程下的本地资源路径。
- `scripts/sim/build_dual_camera_preinsert_scene.py`、`smoke_dual_camera_preinsert.py` 与 `tests/sim/test_dual_camera_preinsert.py` 已接入。测试 2 项通过，覆盖相机时间同步、观测历史、重置与脚本到位。
- OMI 视觉 SAC 的 `make_sim_environment` 和训练脚本已改用当前工程中的视觉环境。一步训练 smoke 完成双相机输入检查、经验写入、SAC 更新和 checkpoint 重载。训练/评估仍未产生有效成功回合。
- Flow 局部仿真、双相机预插接训练路径和接触插入 smoke 不再导入 `omi_shapeforge`。ShapeForge 的其他接触资产生成工具和历史实验资源仍留在迁移队列。
- 已完成接触插入环境的第一轮迁移闭环。`build_contact_scene` 将 Git 忽略的接触资产挂载到当前工程的双相机 URDF 场景，`ContactInsertionEnv` 逐物理步采样模块、插座、柔顺垫和工作台接触，`ContactInsertionTeacher` 保留 ShapeForge 的特权规则教师入口。
- 修正 `scripts/sim/smoke_contact_insertion.py` 的场景输入路径。它现在从原始 URDF 场景临时生成双相机父场景，再挂载接触资产，避免把已派生场景错误地再次当作原始输入。`MUJOCO_GL=egl .venv/bin/python scripts/sim/smoke_contact_insertion.py` 已通过，并输出 10 帧双相机观测、接触任务契约和一次教师动作。
- 接触环境验证脚本已在 EGL 下运行 3 个 seed，插入和回撤均成功。三组均保持头部相机固定、腕部相机历史连续、右臂未被改变，最大采样穿透约 0.0037--0.0039 mm，最小工作台间隙约 0.1295--0.1299 mm。该结果只验证当前等效接触资产和固定工具附着的仿真闭环，不代表机器人自碰撞、真实夹持或真机接触已经验收。
- 接触相关的 11 项离线回归（双相机、Flow 插接、接触训练契约、接管规则与奖励）通过。运行说明见 [`docs/simulation/contact-insertion.md`](../simulation/contact-insertion.md)。
- StereoTacFormer 当前已完成可运行的离线核验：`models/stereo_tacformer_base.pt` 和 `models/residual_actor.pt` 均成功加载，输入零观测后返回有限六维动作；两个 StereoTacFormer/RLPD 单元测试和策略插件测试通过。`scripts/a_insertion_collect.sh --help` 与 `scripts/insertion_v2_teleop.sh --help` 入口可正常解析。
- 当前不能宣称真机闭环已可启动。只读预检显示模型、Python 依赖、模型与 profile/timing 哈希绑定和旧版 `Arm_control` SDK 已就绪，但 ROS 2 Jazzy、控制器消息 overlay、SDK00040800、四份 profile 文件以及腕部/立体相机标定文件仍缺失。预检不会连接设备或发布动作。
- 针对完整 StereoTacFormer 回归，受限沙箱中的只读 HTTP 看板用例无法绑定本机 socket，报 `Operation not permitted`；其余策略与 RLPD 测试通过。该失败是执行环境限制，不能作为模型或策略失败结论。
- 已核对 `local/` 资源依赖并记录在 [`architecture/local-resource-requirements.md`](local-resource-requirements.md)。结论是整个 `local/` 不属于重新训练的必需集合。StereoTacFormer 新训需要代码、Python 环境和新的 `native_episode.npz` 回合数据，旧 OMI `rl_training`、`rl_episodes`、发布模型和旧 SDK 可分别作为复现、推理或真机资源保留。Flow Matching 和视觉 SAC 仿真仍需要各自的 `local/sim/` 资产，视觉 SAC 还需要 SERL ResNet-10 预训练权重。
- ShapeForge 来源规模和当前迁移范围见 [`architecture/shapeforge-migration-inventory.md`](shapeforge-migration-inventory.md)。其中包含 49 个 simulation Python 模块、190 个 perception 脚本、92 个 simulation 脚本和 784 篇 Markdown。当前已优先迁入可复用的插接训练/仿真主链路；其他感知脚本、Isaac 完整 worker/场景端及历史工具未标记完成。
- 建立本机工作区试用标签 `omi-unified-2026-12-17-r1`，范围、离线测试和真机缺项记录于 [`releases/2026-12-17-initial-test-build.md`](../releases/2026-12-17-initial-test-build.md)。这只是本地工作区快照标识，不代表真机验收或 Git tag。
- 采集/审计优先回归通过：原生 `native_episode.npz` 回读、6 步 action chunk 时间连续段处理、native observation 字段校验和合成回合禁止进入真实 BC corpus 共 3 项新测试通过；StereoTacFormer/RLPD 与这些新数据路径测试合计 32 项通过、1 项 HTTP 看板测试因受限沙箱未运行。观测采集周边回归 37 项通过、2 项跳过、1 项 HTTP 服务测试未执行。真实 ROS 采集未启动，预检仍缺 ROS/overlay/SDK/profile/标定，具体项见初始试用版本记录。
- 完整交接清单见 [`releases/2026-12-17-migration-handoff.md`](../releases/2026-12-17-migration-handoff.md)，其中明确记录真机依赖、ShapeForge 尚未归位内容、数据训练边界、HTTP 测试边界和下一步顺序。
