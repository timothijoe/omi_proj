# ShapeForge MuJoCo 双相机训练

当前新资产的接触插入入口见[接触模型、回放、训练与续训](../../omi_shapeforge/tutorials/contact_simulation.md)。下文保留原无接触预插入基线。

需要规则示范时见[采集、观看和规则辅助训练](../../omi_shapeforge/tutorials/rule_demonstrations.md)，新参数为 `--rule-dataset`。下文仍为无示范的最短链路。

主入口为 `scripts/train_shapeforge_sim.sh`，连接相邻 `omi_shapeforge` 的场景与环境。使用 `/data/omi_runtime/envs/omi_sim_train`，默认 EGL，不经过真机启动脚本。

```bash
cd /home/linux/omi_folder
omi_proj/scripts/train_shapeforge_sim.sh \
  --scene-dir /data/omi_runtime/runs/dual_camera_scene_20261121_final \
  --run /data/omi_runtime/runs/my_visual_sim_run \
  --pretrained omi_proj/local/pretrained/serl_resnet10/backbone.pt \
  --episodes 2 --max-steps 100 --updates-per-episode 8 \
  --capacity 512 --batch-size 8 --device cuda
```

`--run` 必须新建。继续同一仿真任务用 `--resume`，省略 `--pretrained`，保持场景、max-steps、capacity 一致。原真机 `run_async_rl.sh` 仍使用其原自动恢复机制。

完整[场景装配、续训和环境安装](../../omi_shapeforge/tutorials/dual_camera_training.md)由 ShapeForge 维护；[训练机制与证据](../docs/agent/training/evolution/shapeforge-simulation.md)记录本仓库职责。当前是无接触预插入训练链路，实际两路 RGB，其他传感器 padding；没有已学会插入的结论。
