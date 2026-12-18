# SRU 导航复现 · Go2 Air + RealSense D435i

本仓库基于 ETH 的 [SRU 仿真环境](https://github.com/leggedrobotics/sru-navigation-sim)，在 Isaac Lab 中用通用 Go2 模型、平地步态和单台前向 D435i 复现导航训练流程。[配套学习库](https://github.com/leggedrobotics/sru-navigation-learning)提供原版 `ActorCriticSRU`、PPO 和 MDPO。机器人平台和传感器配置有调整，本仓库的短程验证不代表论文中的导航成功率。

**服务器初始化**　[给服务器端 AI 的提示词](SERVER_SETUP_PROMPT.md) · [环境与版本](environment/README.md) · [Go2 硬件和训练细节](docs/GO2_AIR_D435I.md)

## 1. 准备两个仓库

把这份带有 Go2 配置的仿真仓库和学习仓库放在同一父目录下。使用本项目的 GitHub 地址获取仿真代码，原作者的上游仓库不含这里的 Go2 任务。以下命令都从仿真仓库根目录执行。

```text
SRU/
├── sru-navigation-sim/
│   ├── run.sh
│   ├── environment/
│   ├── isaaclab_nav_task/
│   └── scripts/
└── sru-navigation-learning/
    └── rsl_rl/
```

若没有学习仓库，可获取本次验证所用的上游版本。已有配套仓库时跳过这一步。

```bash
git clone https://github.com/leggedrobotics/sru-navigation-learning.git ../sru-navigation-learning
git -C ../sru-navigation-learning checkout --detach 760e7b154deb08117fd6cf5e0c0daa32bc02ef3d
```

## 2. 准备环境和资源

使用 Python 3.10、Isaac Sim 4.5.0 和 Isaac Lab 2.1.1。先激活能运行 Isaac Lab 的 Python 环境。若平时用 `isaaclab.sh -p`，设置 `ISAACLAB_PATH` 指向含有该脚本的目录，例如 `export ISAACLAB_PATH="$HOME/IsaacLab-2.1.1"`。其他安装方式见[环境说明](environment/README.md)。

```bash
bash run.sh env
bash run.sh assets
bash run.sh check
```

- `env` 将本机清单写到 `environment/server/`，可与仓库中的 [参考环境](environment/system_info.txt) 比对。
- `assets` 从 NVIDIA Isaac 4.5 获取 Go2 模型、标记和官方平地步态检查点，校验 SHA-256 并导出冻结的 TorchScript 步态。外部资源保存在本地 `assets/`。离线服务器可以从已准备好的机器复制此目录。
- `check` 启动无界面 Isaac Lab，检查两个库的实际导入路径、正式任务、相机位姿及三组冻结网络的 CPU 前向计算。确认输出 `PASS check`，并核对 GPU 可见性。

## 3. 最小验证

```bash
bash run.sh dev
```

默认使用 PPO 和第一张可见 GPU。Dev 用 2×2 地形、16 个并行环境、2 轮训练，合计 512 个导航步。看到 `PASS dev` 和非空 `model_1.pt` 路径，表示最小训练完成。测试输出写到 `test-runs/logs/`。

## 4. 正式训练与回放

资源允许时先用 `bash run.sh smoke 256` 验证正式任务的 6×30 块地形和目标并行数，仅运行 2 轮。若加载地形时显存不足，可尝试 `SIM_DEVICE=cpu AGENT_DEVICE=cuda:0 bash run.sh smoke 16`。单纯减少并行数不会减少地形块数。

以下命令按需单独执行。正式训练从随机初始化的导航策略开始，冻结步态和编码器。固定种子 60，每轮每个环境采集 16 步，默认每 500 轮及结束时保存模型。示例并行数 256 可按资源调整，原场景配置为 2048。

```bash
# 正式 PPO，15000 轮
bash run.sh train 256
```

正式日志和检查点在 `logs/rsl_rl/go2_air_d435i_ppo/`。每次训练创建新目录。以下命令回放所选检查点 32 步，并在检查点旁的 `export/` 中生成策略和深度编码器两个 ONNX 文件。

```bash
bash run.sh play /path/to/model_1000.pt
```

使用 MDPO 时给相应命令加 `ALGO=MDPO`，例如 `ALGO=MDPO bash run.sh dev`。训练与回放需使用相同算法和相同相机配置。

## 复现资料

- [相机、负载和动作上限](isaaclab_nav_task/navigation/config/go2/hardware.yaml) · [任务注册](isaaclab_nav_task/navigation/config/go2/__init__.py)
- [深度特征与注意力](docs/SRU_DEPTH_ATTENTION.md) · [强化学习流程](docs/SRU_RL_TRAINING.md) · [地形与目标](docs/TERRAIN_AND_GOALS.md)
- [上游项目说明与引用](docs/README.md) · [许可证](LICENSE)
