# 双相机 URDF 预插接仿真

当前工程已迁入 URDF 到达环境、双相机派生场景和 10 帧观测环境。运行时使用 OMI 原有 URDF 与光模块网格副本，保存于 Git 忽略的 `local/`。重建场景：

```bash
cd /home/linux/dec_ws/omi_proj
.venv/bin/python scripts/sim/build_dual_camera_preinsert_scene.py
MUJOCO_GL=egl .venv/bin/python scripts/sim/smoke_dual_camera_preinsert.py
.venv/bin/python -m pytest -q tests/sim/test_dual_camera_preinsert.py tests/test_shapeforge_training.py
```

环境每个控制步渲染固定头部与随 TCP 移动的腕部 RGB 相机，均为 128×128，保留十帧历史和相机有效 mask。当前状态与触觉字段为零填充。固定模块附着于 TCP，任务在插座口前停止，接触关闭。相机外参与夹持位姿仍是仿真假设。

原有 OMI 视觉 SAC 训练入口现通过本工程的 `make_sim_environment` 创建该环境。新工程的 `.venv` 与源码路径即可启动入口，场景和权重必须指向忽略版本控制的本机目录。

下面的短运行用于验证采集、视觉输入检查、经验回放、一次 SAC 更新和 checkpoint 重载，不用于评估策略成功率。

```bash
MUJOCO_GL=egl bash scripts/train_shapeforge_sim.sh --scene-dir local/sim/insertion/dual_camera_preinsert_scene --run runs/dual_camera_smoke --pretrained local/pretrained/serl_resnet10/backbone.pt --episodes 1 --max-steps 1 --updates-per-episode 1 --capacity 1 --batch-size 1 --threads 1 --device cpu
```

当前独立副本完成了上述一步运行，两路图像均改变策略输出，SAC 完成一次更新并成功重载 checkpoint。这个 smoke 回合未成功到达目标。
