# StereoTacFormer 精密插拔系统交付包

本交付包包含当前生产版本的完整源码、独立底座训练脚本、预训练/在线残差权重、通用启动脚本、技术文档及单元测试，可在独立机器上直接解压调试与二次开发。

## 目录结构

```text
stereo_tacformer_release/
├── README.md                              # 本快速指南
├── pyproject.toml                         # Python 包与依赖定义
├── docs/
│   └── stereo_tacformer_dev_guide.md      # 架构、契约、在线RL、安全护盾与二次开发完整文档
├── src/omi_hil_rl/                        # 核心策略、在线残差RL、观测、执行前端与安全门禁源码
├── attention_insertion/                   # 双目视觉、标定投影与几何动力学依赖包
├── ros2/                                  # ROS 2 控制器与传感器源码包
├── configs/
│   ├── a_insertion_spacepilot_v1.json     # SpacePilot PRO 物理按键映射
│   └── runtime/                           # 实机标定、投影裁剪与时序配置文件
├── models/
│   ├── stereo_tacformer_base.pt           # 冻结多模态 Transformer 底座权重 (10.40M)
│   ├── residual_actor.pt                  # 当前生产在线残差强化学习完整快照
│   └── latest_actor.json                  # 热更新索引（与 base/residual SHA256 严格绑定）
├── scripts/
│   ├── train_stereo_tacformer.py          # 独立无外部依赖的底座训练脚本
│   ├── a_insertion_collect.sh             # 观测 / 影子 / 策略执行 / 审计统一入口
│   ├── insertion_v2_teleop.sh             # 机械臂底层接收端与标定工具入口
│   └── launch/                            # 通用参数化实机启动模板（自动解析相对路径）
└── tests/a_insertion/                     # 策略与在线 RLPD 全套单元测试
```

## 快速上手（无需连接机器人）

### 1. 环境准备

- 推荐 Python `3.12+`，安装核心依赖：
  ```bash
  pip install "numpy>=2,<3" "torch>=2.6,<3" "scipy" "PyYAML>=6,<7" "pytest>=8,<10" "opencv-python-headless" "pillow"
  ```
- 如需连接真机与 ROS 2 传感器，需安装 ROS 2 Jazzy 并构建 `ros2/` 下的工作空间。

### 2. 一键运行全部单元测试

```bash
cd stereo_tacformer_release
PYTHONPATH=src:. pytest -q \
  tests/a_insertion/test_stereo_tacformer.py \
  tests/a_insertion/test_stereo_spatial_rlpd.py
```

### 3. 快速验证模型加载与 CPU 推理耗时

```bash
PYTHONPATH=src:. python -c "
import time, numpy as np, torch
from omi_hil_rl.a_insertion.multirate import PERIOD_NS, STATE_DIM
from omi_hil_rl.a_insertion.multirate.model import CachedPolicy

torch.set_num_threads(3)
pol = CachedPolicy.load('models/residual_actor.pt', device='cpu')
pol.force_guard_enabled = True
pol.anti_stall_enabled = True
pol.warm_up()

rng = np.random.default_rng(0)
rgb = rng.integers(0, 256, size=(3, 3, 128, 128), dtype=np.uint8)
st = rng.normal(0, 0.2, size=(10, STATE_DIM)).astype(np.float32)
sm = np.ones_like(st, dtype=bool)
tc = rng.normal(0, 0.2, size=(3, 2, 5, 16, 24)).astype(np.float32)
tm = np.ones((3, 2, 5), dtype=bool)

lats = []
for i in range(1, 35):
    anc = i * PERIOD_NS
    t0 = time.perf_counter()
    a = pol.step('demo', anc, [anc]*3, rgb, st, sm, tc, tm)
    lats.append((time.perf_counter() - t0) * 1000.0)
print('action:', np.round(a, 4), '| CPU(3t) p50 ms:', round(float(np.median(lats[5:])), 2))
"
```

### 4. 独立训练底座模型

```bash
PYTHONPATH=src:. python scripts/train_stereo_tacformer.py \
  --run /path/to/your_run_dir \
  --output models/custom_base.pt \
  --steps 10000 --batch-size 16 --device cuda
```

### 5. 完整架构与二次开发文档

详见 [docs/stereo_tacformer_dev_guide.md](docs/stereo_tacformer_dev_guide.md)。
