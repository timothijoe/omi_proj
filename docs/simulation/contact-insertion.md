# 接触插入仿真

接触版本建立在当前 OMI 的双相机 URDF 场景上，并把 ShapeForge 的等效接触资产挂载到同一套机器人、头部相机和腕部相机。实现位于 `src/omi_hil_rl/sim/insertion/`，入口位于 `scripts/sim/`。

接触资产、机器人网格和运行产物保存在 Git 忽略的 `local/` 与 `runs/`。仓库只保存场景构造器、环境、规则教师和验证代码。

## 单步 smoke

```bash
cd /home/linux/dec_ws/omi_proj
MUJOCO_GL=egl .venv/bin/python scripts/sim/smoke_contact_insertion.py
```

这个入口从原始 URDF 场景临时生成双相机父场景，再挂载接触资产。输出包含接触资产 ID、场景哈希、十帧 RGB 观测形状、教师动作和当前接触测量。

## 重建接触场景

```bash
.venv/bin/python scripts/sim/build_contact_insertion_scene.py \
  --source local/sim/insertion/dual_camera_preinsert_scene \
  --asset local/sim/insertion/contact_asset_r03 \
  --output local/sim/insertion/contact_scene_r03
```

场景清单会保存接触资产清单哈希、网格哈希、目标位姿和当前接触范围。输出目录已经存在时请使用新的输出目录，避免覆盖本机实验结果。

## 多初态验证

```bash
MUJOCO_GL=egl .venv/bin/python -m omi_hil_rl.sim.insertion.contact_validate \
  --scene local/sim/insertion/contact_scene_r03 \
  --output runs/contact_validation_r03
```

当前验证覆盖三个 seed 的插入和回撤循环、逐物理步接触采样、双相机历史、固定头部相机和右臂不变性。当前等效资产的验证结果记录在 [`architecture/migration-log-2026-12-17.md`](../architecture/migration-log-2026-12-17.md)。

成功条件和奖励使用 `ContactInsertionEnv` 的任务契约。`ContactInsertionTeacher` 是特权规则教师，只用于生成仿真基线与回归，不代表可直接部署到真实机器人。

当前边界仍包括机器人自碰撞、真实夹持、现场接触参数、相机标定和触觉输入。它们需要设备与测量数据到位后单独验收。原始数据、标定、SDK 和权重继续留在 GitHub 之外。
