# Isaac规则反馈RL复现

50段场景示范使用`run_isaac_diverse_study.py`与`diverse-50`预设；dataset v2必须通过支持专家后缀掩码的加载器读取，不能将完整ready轨迹直接当作全段专家动作。见[数据／操作与结果](../../omi_shapeforge/docs/agent/simulation/evolution/diverse-demonstrations.md)。


新一轮`staged-retrain`预设及受监督启动入口见[重训记录](../docs/agent/training/evolution/isaac-staged-retraining.md)；每次使用新输出目录，不能将旧经验直接接入新执行合同。

最新分阶段输入的[在线恢复配置、三例验证及启动命令](../../omi_shapeforge/docs/agent/simulation/evolution/online-insertion-recovery.md)单独记录；worker新增恢复执行配方，旧检查点和经验不能绕过合同核查复用。下方保留旧合同实验的历史复现参数。

## 2026-11-23顺滑通道候选重训

这是用户明确授权的未完成物理验收环境上的探索实验，状态见[重训记录](../docs/agent/training/evolution/isaac-smooth-retraining.md)。不要覆盖旧运行目录或混用旧数据。

worker增加以下参数，并将transfer指向`/data/omi_runtime/runs/smooth_guide_20261122/r06/robot_transfer`：

```text
--max-steps 600 --physics-dt .0001 --teacher-min-step-mm .05 --target-overtravel-mm .1
```

learner的`init`同时增加`--max-steps 600 --preset smooth-retrain`。该预设固定训练／验证成功示范配额4／2、BC3000次、Critic预热128次、每在线回合256次更新，以及700～703四个测试种子。collect会按预先登记的候选种子依序采集，失败回合保留但不进入成功示范集。

其余命令同下方历史流程，但RL先`--episodes 3`，再以独立进程`--episodes 6 --resume`。新合同包含完整执行参数，worker重连时检查一致；评估不调用规则，也不套用规则末段限速。当前力门控仍只检查控制时刻，需同时查看报告中的子步峰值和穿透。

本次实际采集的520／521／523失败，仅522成为成功验证段，故原collect按配额检查退出1。在学习和测试之前已保存`protocol_initial.json`并通过`protocol_revision.json`明确修订为4段训练＋1段独立验证，其他预算和保护不改；随后用运行根的`continue_learning.py`继续五个学习阶段。此修订只针对已核实的成功数据，不能把任意collect错误忽略后继续。完整失败、修订和结果见上述记录，最终BC／RL均为0/4。

以下为11月22日历史pilot的参数与命令，不能将其350步／0.2 ms设置与新合同混用。

环境为`/data/omi_runtime/envs/omi_sim_train`。Isaac使用其自带Python，worker与learner分进程；全程仅仿真。先读[学习记录](../docs/agent/training/evolution/isaac-rule-feedback.md)和[环境合同](../../omi_shapeforge/docs/agent/simulation/evolution/isaac-rule-feedback-rl.md)。

## 启动Isaac worker

在ShapeForge根目录，使用未存在的输出目录/socket路径。优先停止自己打开的旧Isaac查看进程以释放资源，保留其他用户进程。

```bash
cd /home/linux/omi_folder/omi_shapeforge
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH \
 /data/isaac-sim-5.1.0/python.sh -u scripts/simulation/isaac_rl_worker.py \
 --transfer /data/omi_runtime/runs/right_arm_park_20261122/transfer \
 --output /data/omi_runtime/runs/isaac_rl_NEW/worker \
 --socket /data/omi_runtime/runs/isaac_rl_NEW/worker.sock
```

等待`WORKER_READY`。训练必须实际渲染，`--no-render`诊断模式不能作为训练输入。socket只允许同用户访问，不使用pickle或外部网络。

## 采集、学习、独立续训和评估

另一个终端设置当前源码路径：

```bash
export PYTHONPATH=/home/linux/omi_folder/omi_proj/src:/home/linux/omi_folder/omi_shapeforge/src
TRAIN_PY=/data/omi_runtime/envs/omi_sim_train/bin/python
STUDY=/data/omi_runtime/runs/isaac_rl_NEW/study
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback init --run "$STUDY" \
 --socket /data/omi_runtime/runs/isaac_rl_NEW/worker.sock \
 --transfer /data/omi_runtime/runs/right_arm_park_20261122/transfer \
 --pretrained /data/omi_runtime/baselines/omi_transfer_20261120_004618/omi_proj/local/pretrained/serl_resnet10/backbone.pt
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback collect --run "$STUDY"
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback bc --run "$STUDY"
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback evaluate --run "$STUDY" --kind bc
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback rl --run "$STUDY" --episodes 2
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback rl --run "$STUDY" --episodes 3 --resume
$TRAIN_PY -m omi_hil_rl.training.isaac_rule_feedback evaluate --run "$STUDY" --kind rl
```

`init`建立固定合同/种子和初始模型，`collect`要求两段训练和一段验证示范完整成功。失败稿保留，不能伪造成功示范。策略评估没有规则接管、没有规则限速动作替换，也不会写入训练replay；超力/侵入算失败，超时单独截断。

不要复用旧运行目录或导入不同合同的旧replay。修改资产、相机ROI或奖励需新合同/新运行；`--resume`只用于同一合同下完整回合检查点。

结果看`bc/report.json`、`rl/history.json`、`rl/metrics.json`、`rl/resume_*.json`和两个`evaluation_*/report.json`。训练接管到位与独立策略成功率分开解释。使用已有编码器不是已经证明真实设备迁移成功。
