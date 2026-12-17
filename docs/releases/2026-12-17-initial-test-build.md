# OMI 统一工程初始试用版本 · 2026-12-17

## 版本标识

当前工作区试用快照标识为 `omi-unified-2026-12-17-r1`。这是供本机检查和今晚联调识别的工作区版本标识，不是 Git tag，也不是已经完成真机验收的发布版。

统一工程根目录为 `/home/linux/dec_ws/omi_proj`。ShapeForge 的完整迁移清单见[ShapeForge 迁移清单](../architecture/shapeforge-migration-inventory.md)。

## 当前包含

- OMI 项目基底和 StereoTacFormer release 功能，包含真机采集入口、离线审计、模型加载、影子推理接口和策略执行资格检查。
- ShapeForge 相关的 Flow Matching 局部插接、双相机 URDF 预插接和等效接触插入主链路。
- ShapeForge 相关的 Isaac/层级插接训练代码和已归入 OMI 包名下的部分共享模块。
- 项目内私有模型、标定、SDK、相机 profile 和仿真资产保持在 Git 忽略的本机目录。

## 数据采集与审计检查

2026-12-17 在本机完成以下离线检查：

- StereoTacFormer 底座和残差检查点均成功加载。零观测推理均返回有限六维动作。
- StereoTacFormer/Residual RLPD 算法回归与数据读取相关测试共 32 项通过，另有 1 项需要本机 HTTP 服务的测试未在受限环境中执行。
- 采集、记录、审计/回放、接收端预检及既有观测控制回归共 37 项通过，2 项跳过，1 项依赖 HTTP 服务的测试未执行。
- 新增的原生 `native_episode.npz` 回读/Flow chunk/时间断点契约和合成数据排除测试通过。
- 采集观察器、离线审计、数据准备及相机重导出模块的 CLI help 均可运行。
- 对模拟采集目录执行只读审计时，审计明确阻止将其作为真实人类示范训练集。此项验证了拒绝路径，不代表真实采集已完成。

## 真机采集状态

`scripts/preflight_real.py` 返回 `software_ready: false`。模型、Python 依赖、当前模型与 profile/timing 哈希绑定及旧版 `Arm_control` SDK 文件通过检查。现场采集仍缺少 ROS 2 Jazzy、控制器消息 overlay、SDK00040800、四份 profile 文件和腕部/头部相机标定。原 `/home/linux/omi_folder/omi_proj` 副本中也未找到这些 profile/标定文件。

因此当前工作区可以验证策略推理、数据格式和离线审计行为，但本机尚未达到真实传感器采集与机器人执行预检条件。不要把仿真 smoke 或算法单测描述为真机采集通过。

## 测试边界

- HTTP 看板/查看器需要监听 `127.0.0.1`。当前受限执行环境拒绝 socket bind，因此相应测试未完成。其余通过的测试结果不覆盖该项。
- 当前运行环境无 ROS 2 Jazzy，未启动 observer ROS 节点、相机、触觉传感器、接收端或机器人。
- `omi_shapeforge` 来源中仍有 190 个 perception 脚本、92 个 simulation 脚本、49 个 simulation Python 模块和 784 篇文档。已迁入的功能范围和未迁入项列于迁移清单。
- 仿真可以后续继续迁移和验收。该版本不声称 Isaac worker、全部 ShapeForge 感知工具或完整 sim-to-real 工作流已完成。

## 今晚使用前的本地检查

下面命令只做只读文件/软件预检：

```bash
cd /home/linux/dec_ws/omi_proj
.venv/bin/python scripts/preflight_real.py
```

真机采集入口说明位于 [`scripts/a_insertion_collect.sh --help`](../../scripts/a_insertion_collect.sh) 和[StereoTacFormer 快速指南](../../STEREOTACFORMER.md)。当前预检缺项补齐前，只能使用与现场硬件无关的离线数据/模型检查。
