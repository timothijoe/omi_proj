# 接触插入策略对照：10回合BC＋20回合带接管RL

本入口只连接固定的MuJoCo场景，不使用真机ROS启动器。完整结果、失败对照与限制见[试验纪传](../docs/agent/training/evolution/contact-intervention-study.md)。原有r03资产、旧训练任务和数据不覆盖。

## 已完成结果

实验目录 `/data/omi_runtime/runs/contact_intervention_study_20261121/`。

- [RL无接管成功视频](/data/omi_runtime/runs/contact_intervention_study_20261121/final_comparison/rl_success_video/policy.mp4)
- [对比图](/data/omi_runtime/runs/contact_intervention_study_20261121/final_comparison/comparison.png)
- [比较及新初态确认报告](/data/omi_runtime/runs/contact_intervention_study_20261121/final_comparison/report.json)

## 新建并采集

以下均从工作区根目录执行。输出root必须未存在，初始化后保持协议不变；更改实验设置应使用新目录。

```bash
cd /home/linux/omi_folder
export PYTHONPATH=omi_proj/src:omi_shapeforge/src
export MUJOCO_GL=egl

/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study init \
  --root /data/omi_runtime/runs/my_contact_study \
  --scene /data/omi_runtime/runs/contact_robot_scene_20261121_final \
  --pretrained omi_proj/local/pretrained/serl_resnet10/backbone.pt

/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study collect \
  --root /data/omi_runtime/runs/my_contact_study
```

默认10个训练回合，验证另留2回合；最终测试种子不用于示范。规则数据为 `scripted_demo`，不是human。奖励合同与旧负距离奖励不同，不导入旧replay。

## 两个BC候选

```bash
/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study bc \
  --root /data/omi_runtime/runs/my_contact_study --name bc_plain --rotation-weight 1

/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study bc \
  --root /data/omi_runtime/runs/my_contact_study --name bc_rotation10 --rotation-weight 10
```

每个候选3000次更新，同初始化和数据。闭环验证使用种子520／521，不以训练loss直接判成功。

## 第一轮在线RL及续训

```bash
/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study rl \
  --root /data/omi_runtime/runs/my_contact_study
```

1000次Critic预热后执行20回合，按新增在线transition数更新。策略请求和实际执行动作分开记录，规则接管标为 `scripted_intervention`，其实际动作进入replay；不是把被替换的策略提议当成执行标签。

中断后在同一命令加 `--resume`。程序恢复保存的更新计数，继续未完成回合的更新预算；未完成采集回合保留并排除。底层replay仍要求干净checkpoint，不宣称可自动恢复任意硬中断的脏文件。

## 有界探索组合和等数据对照

第一轮完成后：

```bash
/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study rl \
  --root /data/omi_runtime/runs/my_contact_study --variant bounded

/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_intervention_study bc-control \
  --root /data/omi_runtime/runs/my_contact_study
```

有界组合继承第一轮同一个1000步预热状态，再运行20回合，采用均值＋std0.05／clip0.15、SAC旋转模仿权重10；不是逐项隔离的单因素试验。本轮它自主测试失败，不作为默认改进方案。

BC对照以共享只读方式打开完成的第一轮replay，不写回数据，匹配Actor更新数但使用最终保留池，采样时序与在线RL不同。

## 最终确认

```bash
/data/omi_runtime/envs/omi_sim_train/bin/python \
  -m omi_hil_rl.training.contact_study_report \
  --root /data/omi_runtime/runs/my_contact_study
```

按预先登记的验证标准选候选，并用新种子800–803确认候选、BC和第一轮RL，生成对比图和成功回放。测试时没有接管、不会写入replay；控制时刻模拟接触力超过10N计失败。该阈值未实物标定，不是硬件保护认证。

本轮结果只支持固定场景、小范围初态的可行性；不能以训练19/20或20/20的接管成功率替代无接管测试。
