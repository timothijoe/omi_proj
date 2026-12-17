# `local/` 资源与重新训练依赖

`local/` 是本机私有资源目录，当前约 1.8 GiB。它被 Git 忽略，内容同时包含旧 OMI 实验、仿真资产、SDK、预训练权重和运行数据。不能把整个目录看成某个训练入口的统一依赖。

## StereoTacFormer 从新数据开始训练

底座训练入口是 `scripts/train_stereo_tacformer.py`。它直接读取一个或多个运行目录中的：

```text
<run>/episodes/<episode>/native_episode.npz
```

因此重新训练真正需要的是：

| 资源 | 是否必需 | 说明 |
| --- | --- | --- |
| `src/omi_hil_rl/a_insertion/` | 是 | StereoTacFormer、观测契约和数据读取实现。 |
| `attention_insertion/` | 是 | 观测和几何相关的工程包。 |
| Python 环境 | 是 | `numpy`、`torch`、`scipy`、`opencv`、`Pillow` 等。 |
| 新的 `native_episode.npz` 数据 | 是 | 没有有效成功回合时，训练入口会拒绝开始。当前 `local/` 中没有被确认的新 StereoTacFormer 训练数据集。 |
| `--backbone` 指定的 ResNet-18 权重 | 否 | 参数是可选的。省略时可以从随机初始化开始，但结果不能与发布包底座直接比较。 |
| `models/stereo_tacformer_base.pt` | 否 | 它是已有底座检查点，用于推理或继续实验。 |
| `models/residual_actor.pt` | 否 | 它是已有残差策略，用于推理或继续残差学习。 |
| `local/rl_training/` | 否 | 旧 OMI BC/RL 运行和检查点，只有复现实验或续训时才需要。 |
| `local/rl_episodes/` | 否 | 旧 OMI 录制回合，不能自动成为 StereoTacFormer 数据。 |
| `local/vendor/` | 否（离线训练） | 主要是旧版 SDK 和厂商资源。真机执行时才需要对应 SDK 和 ROS overlay。 |

新训练可以把输出写到新的运行目录，不需要覆盖 `models/` 中的发布检查点。例如：

```bash
cd /home/linux/dec_ws/omi_proj
PYTHONPATH=src:. .venv/bin/python scripts/train_stereo_tacformer.py \
  --run /path/to/new_native_runs \
  --output /path/to/new_outputs/stereo_tacformer_base.pt \
  --steps 10000 --batch-size 16 --device cuda
```

这条路径是离线底座行为克隆训练。它不会连接机器人，也不会使用 `local/rl_training` 中的旧经验池。

## ShapeForge 仿真重新训练

不同仿真入口有自己的最小资源集：

| 训练入口 | 当前需要的 `local/` 资源 |
| --- | --- |
| Flow Matching + RL | `local/sim/flow_insertion/runtime/`。其中包含场景和碰撞/视觉资产。 |
| 双相机 OMI SAC | `local/sim/insertion/robot_urdf_mvp_20261120T090059Z/scene/` 及生成的双相机场景。 |
| 接触插入仿真 | `local/sim/insertion/contact_asset_r03/` 和双相机父场景。 |
| 视觉 SAC / ShapeForge 视觉训练 | `local/pretrained/serl_resnet10/backbone.pt`，用于初始化 SERL ResNet-10。 |

这些资源仍然不进入 GitHub。删除它们后，代码和测试仍可导入，但对应仿真训练入口无法构建场景或初始化视觉骨干。

## 真机运行

真机运行需要传感器、ROS、控制器消息 overlay、经过哈希绑定的 profile/标定文件和厂商 SDK。它与“从新数据做离线训练”的依赖不同。当前旧版 `Arm_control` SDK 保存在 `local/vendor/optical_module_pu/`，SDK00040800 和若干标定文件仍待补齐，具体状态以 `scripts/preflight_real.py` 为准。

## 保留策略

- 可以清理旧的 `local/rl_training/`、`local/rl_episodes/`、`local/transfer_bc_seed/` 和旧模型，但清理前会失去历史复现和续训能力。
- `local/sim/` 应保留到仿真迁移和回归稳定完成。
- `local/vendor/` 应保留到旧 SDK 兼容性确认和真机环境切换完成。
- 私有数据、标定、SDK、检查点和运行产物继续留在 GitHub 之外，只在文档中记录路径、来源和哈希。
