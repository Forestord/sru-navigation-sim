# Go2 Air + RealSense D435i 适配与训练

在训练服务器上使用 Isaac Sim 4.5.0、Isaac Lab v2.1.1、Python 3.10 和 ETH 的 `sru-navigation-learning`。先准备一个能在仿真里驱动 Go2 的步态，再冻结它，从随机权重训练自己的 SRU 导航网络。训练完成后导出导航策略和深度编码器，供工控机推理。

首次运行建议按照[快速开始](../README.md)执行 `bash run.sh assets`、`bash run.sh check` 和 `bash run.sh dev`。脚本会准备官方平地步态。下面保留各参数的来源、可选的自训步态和手动运行方法。

## 适配改动

### Go2 Air

- **机器人、关节与碰撞。** 使用 Isaac Lab 的通用 Unitree Go2 模型作为 Go2 Air 的仿真模型，沿用官方平地任务的关节顺序、默认关节姿态和动作比例。导航动作接口支持只控制 12 个腿关节，Go2 配置省略了轮关节控制项。跌倒相关的碰撞检测使用 `base`、髋部和大腿的连杆名称。[Go2 环境配置](../isaaclab_nav_task/navigation/config/go2/navigation_env_cfg.py) · [腿部动作接口](../isaaclab_nav_task/navigation/mdp/navigation/actions/navigation_se2_actions.py)
- **两级控制。** SRU 以 **5 Hz** 输出前进、横移和转向三个动作，经过 `tanh`、速度缩放和滤波后转换成机身速度指令。底层 Go2 步态以 **50 Hz** 跟踪指令，控制 12 个腿关节。步态从外部 TorchScript 文件加载，代码会检查模型是否能处理当前观测和动作形状。[动作处理](../isaaclab_nav_task/navigation/mdp/navigation/actions/navigation_se2_actions.py)
- **速度与负载。** 默认将前后、横向速度上限都设为 `0.5 m/s`，偏航角速度上限设为 `1.0 rad/s`。可在硬件配置中填写实测负载质量，仿真会把它加到躯干原质心。[硬件配置](../isaaclab_nav_task/navigation/config/go2/hardware.yaml)

### RealSense D435i

- **相机模型。** 将一台前置射线深度相机挂到 Go2 的 `base`。用 D435i 深度流的分辨率、内参、双目基线和安装外参配置相机。保持整幅视场，将内参换算到宽 **64**、高 **40** 的输入尺寸。[内参换算](../isaaclab_nav_task/navigation/config/go2/hardware.py) · [相机配置](../isaaclab_nav_task/navigation/config/go2/navigation_env_cfg.py)
- **随机化与深度观测。** 训练时对相机安装位置和角度做扰动。Actor 使用加入双目噪声和延迟的深度特征，Critic 使用干净的深度特征。深度以米为单位，超量程或无效的值置零。[深度观测](../isaaclab_nav_task/navigation/mdp/observations.py) · [深度编码与噪声](../isaaclab_nav_task/navigation/mdp/depth_utils/depth_noise_encoder.py)
- **沿用深度编码器。** 默认加载并冻结仓库自带的 `vae_pretrain_new.pth`。编码输出为 `[B,64,5,8]`，每张图展平成 2560 个特征，和 16 个机身状态与目标数值组成 2576 维 Actor 输入。Go2 任务遇到权重缺失或不匹配会直接报错。训练自己的导航策略可以先沿用这份编码器。[冻结编码器](../isaaclab_nav_task/navigation/navigation_env.py)

### 训练和导出

- 注册了 Go2+D435i 的 PPO、MDPO 正式训练、轻量 Dev 和 Play 任务，复用作者的单相机 `ActorCriticSRU`。Go2 日志分实验目录记录，默认用 TensorBoard。训练脚本会把指定的 `--device` 和 `--seed` 同时传给环境和训练器。[任务注册](../isaaclab_nav_task/navigation/config/go2/__init__.py) · [训练入口](../scripts/train.py)
- 回放脚本能把**同一次加载的**导航策略和深度编码器导出为 `policy.onnx`、`vae_encoder.onnx`。实机推理需要读取 D435i 深度、里程计和 IMU，再向 Go2 的高层运动接口发速度，本次适配提供到仿真训练和模型导出这一步。[导出入口](../scripts/play.py)

## 0. 准备服务器环境和仓库

先复用服务器上可工作的 Isaac Sim 4.5.0 和 Isaac Lab 2.1.1 环境。通过[版本对照与依赖说明](../environment/README.md)确认解释器、PyTorch 和 GPU。下文用 `sru45` 作为手动安装时的 Conda 环境示例名，使用已有环境时请替换激活命令。

以下命令假设三个仓库都在服务器用户的主目录下。

| 目录 | 用途 |
|---|---|
| `~/IsaacLab-2.1.1` | 启动 Isaac Sim、创建物理仿真，并提供 Go2 平地步态训练任务。 |
| `~/sru-navigation-sim` | 使用包含 `isaaclab_nav_task/navigation/config/go2/` 的适配版本。此仓库提供 Go2+D435i 导航任务、地形、奖励、传感器配置和训练入口。 |
| `~/sru-navigation-learning` | ETH 发布的训练库，提供 `ActorCriticSRU`、PPO、MDPO 和训练循环。包的导入名仍为 `rsl_rl`。[作者训练仓库](https://github.com/leggedrobotics/sru-navigation-learning) |

两个仓库的目录关系、学习库参考版本和资源下载方法见[快速开始](../README.md)。

## 1. 自行训练 Go2 仿真步态（可选）

导航任务需要一个与 `Isaac-Velocity-Flat-Unitree-Go2-v0` 接口一致的步态文件。若已有经验证匹配的 `exported/policy.pt`，保留它的实际路径并进入第 2 步。要自己训练步态，请在尚未将作者的 `sru-navigation-learning` 加到 `PYTHONPATH` 的终端执行。这一步的训练脚本使用 Isaac Lab 配套的原版 RSL-RL。

```bash
conda activate sru45
cd "$HOME/IsaacLab-2.1.1"
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Flat-Unitree-Go2-Play-v0 --num_envs 1 --headless
```

官方回放脚本默认选择最近一次步态训练的检查点，也可传 `--checkpoint` 指定。看到检查点旁生成 `exported/policy.pt` 后，可以用 `Ctrl+C` 退出回放。用下面的命令找到导出文件的绝对路径。

```bash
find "$HOME/IsaacLab-2.1.1/logs/rsl_rl/unitree_go2_flat" -type f -path '*/exported/policy.pt'
```

这个步态 TorchScript 的输入为 **48 维**，依次是机身线速度、角速度、重力方向、速度指令、12 个相对关节角、12 个相对关节速度和上次 12 维步态动作。输出为 **12 个关节位置偏移**，使用原任务的 0.25 比例和默认关节姿态。若只有 `model_*.pt`，先用上面的官方回放命令导出。带地形扫描的 rough 步态或其他关节顺序需要适配观测和动作配置。[Isaac Lab Go2 平地任务](https://github.com/isaac-sim/IsaacLab/blob/v2.1.1/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/flat_env_cfg.py)

## 2. 设置相机、负载和速度

编辑 [hardware.yaml](../isaaclab_nav_task/navigation/config/go2/hardware.yaml)，或用 `SRU_GO2_CONFIG` 指定该文件的完整副本。训练和导出同一策略时保留同一份配置及编码器权重。

| 设置 | 默认值和含义 |
|---|---|
| `depth_size`、`intrinsics` | 640×480 整帧，初始估算 `fx, fy, cx, cy = 417, 400, 319.5, 239.5`。用 `rostopic echo -n 1 /camera/depth/camera_info` 读取所用深度流的 `width, height` 及校正后投影矩阵 `P[0], P[5], P[2], P[6]`。命令中的话题按实机发布的深度 `CameraInfo` 替换。 |
| `mount_xyz_m`、`mount_rpy_deg` | AC1 V6 支架的标称深度原点相对 Go2 的 `base` 向前 0.3227 m、向左 0.0173 m、向上 0.1174 m。相机水平朝前，横滚、俯仰、偏航均为 0°，正俯仰表示下俯。 |
| `position_jitter_m`、`angle_jitter_deg` | 每回合三个位置轴各扰动最多 2 cm，横滚、俯仰、偏航各最多 2°、7.5°、2°。俯仰覆盖上仰 7.5° 到下俯 7.5°。Play 使用标称位姿。 |
| `baseline_m`、`depth_range_m` | D435i 双目基线 0.050 m，默认训练有效深度为 0.35–4.0 m。射线相机和双目噪声共用按分辨率换算后的焦距。 |
| `velocity_limits` | `[0.5, 0.5, 1.0]`，分别为机身前后、横向速度（m/s）和偏航角速度（rad/s）。与工控机 Go2 驱动的速度限制核对。 |
| `payload_mass_kg` | 默认 0。称量工控机、电池、相机和支架后填入总质量，仿真将其加在躯干原质心。偏置负载的质心和碰撞外形需要另外建模。 |

将 V6 装配模型的机身与仿真 Go2 网格对齐后，支架的 AC1 第一排配件孔上表面中点约为 `[71.88, -0.22, 69.00]` mm。相机背面两孔中点再向前 `125.62 + 104.46` mm、向上 `20 + 28.4` mm。按 [D435i 机械图与深度原点定义](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf#page=89)及 [RealSense 相机模型](https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro#L35-L58)，从该中点向前 `25.05 − 0.10 − 4.20 = 20.75` mm、向左 17.5 mm 得到原生深度流的原点。支架前脚与背板顶面的高差暂按设计值 12.5 mm，装车后以实测为准。

## 3. 手动训练导航策略

在新的训练终端中准备导航环境。这里用该终端的 `PYTHONPATH` 选择作者在 RSL-RL 基础上扩展的 `rsl_rl`。训练循环每轮让 SRU 在仿真中采样动作、收集奖励和下一步观测，再用 PPO 或 MDPO 更新上层网络。步态和深度编码器在这一阶段保持冻结。

```bash
conda activate sru45
cd "$HOME/IsaacLab-2.1.1"
export NAV_REPO="$HOME/sru-navigation-sim"
export LEARNING_REPO="$HOME/sru-navigation-learning"
export PYTHONUTF8=1  # Isaac Sim 保存包含中文的 Git 差异时使用 UTF-8
./isaaclab.sh -p -m pip install -e "$NAV_REPO"
./isaaclab.sh -p -m pip install GitPython onnx
export PYTHONPATH="$LEARNING_REPO${PYTHONPATH:+:$PYTHONPATH}"
export SRU_GO2_LOCOMOTION_POLICY="/实际的步态运行目录/exported/policy.pt"
./isaaclab.sh -p -c 'import rsl_rl; from rsl_rl.modules import ActorCriticSRU; print(rsl_rl.__file__)'
```

把 `SRU_GO2_LOCOMOTION_POLICY` 换成第 1 步找到的真实路径。也可以把文件放在本仓库的 `isaaclab_nav_task/navigation/assets/data/Policies/locomotion/go2/policy.pt`，使用默认路径。上面最后一条命令打印的 `rsl_rl` 路径应指向 `sru-navigation-learning`。

先运行 Dev 任务。它用 2×2 的小地形和 16 个并行环境，验证步态、深度编码器和训练入口能否一起运行。跑完两轮后，可以在日志目录找到短程检查点。

```bash
./isaaclab.sh -p "$NAV_REPO/scripts/train.py" \
  --task Isaac-Nav-PPO-Go2-D435i-Dev-v0 --num_envs 16 --max_iterations 2 --headless
```

Dev 跑通后，可在显存充足的机器上启动正式 PPO 训练。下面的 256 个并行环境是示例。正式任务会先加载 6×30 块组合地形，减少 `--num_envs` 不会缩小地形。在本机 8 GB 显卡上建议使用 Dev 任务验证 GPU 训练。要在 CPU 验证完整地形，可给正式任务传入 `--device cpu --num_envs 8 --max_iterations 2`。

```bash
./isaaclab.sh -p "$NAV_REPO/scripts/train.py" \
  --task Isaac-Nav-PPO-Go2-D435i-v0 --num_envs 256 --headless
```

| 用途 | PPO | MDPO |
|---|---|---|
| 小规模验证 | `Isaac-Nav-PPO-Go2-D435i-Dev-v0` | `Isaac-Nav-MDPO-Go2-D435i-Dev-v0` |
| 正式训练 | `Isaac-Nav-PPO-Go2-D435i-v0` | `Isaac-Nav-MDPO-Go2-D435i-v0` |
| 回放与导出 | `Isaac-Nav-PPO-Go2-D435i-Play-v0` | `Isaac-Nav-MDPO-Go2-D435i-Play-v0` |

如果重训过深度 VAE，可在训练和导出前设置 `SRU_GO2_DEPTH_ENCODER`，指向同结构的完整 VAE 状态字典。导航 PPO 每轮从各并行环境采集 16 个导航步，每步对应 0.2 秒仿真时间。Critic 还读仿真地形扫描和时间。日志以启动训练时的工作目录为根，PPO 写到 `logs/rsl_rl/go2_air_d435i_ppo`，MDPO 写到 `logs/rsl_rl/go2_air_d435i_mdpo`。

```bash
find "$PWD/logs/rsl_rl/go2_air_d435i_ppo" -type f -name 'model_*.pt'
```

这条命令在训练的启动目录执行。查找 MDPO 检查点时，把路径里的 `go2_air_d435i_ppo` 改为 `go2_air_d435i_mdpo`。

## 4. 用自己的检查点回放并导出

沿用第 3 步的环境、相机配置、仿真步态和冻结编码器。把下面的 `model_1000.pt` 路径换成自己的导航训练检查点，使用与训练算法对应的 Play 任务。`--checkpoint` 读取 PyTorch 训练检查点，`--export_onnx` 开启导出。

```bash
./isaaclab.sh -p "$NAV_REPO/scripts/play.py" \
  --task Isaac-Nav-PPO-Go2-D435i-Play-v0 --num_envs 1 \
  --checkpoint "/实际的导航运行目录/model_1000.pt" --export_onnx --max_steps 32 --headless
```

检查点所在目录下会创建 `export/`。上面的命令让每个环境回放 32 个导航步后退出。省略 `--max_steps` 可持续回放。Play 使用标称相机位姿、当前帧深度和固定的低通滤波系数 0.5，关闭了训练时的双目噪声和观测延迟。假设你按本文命令从 `~/IsaacLab-2.1.1` 启动 PPO 训练，目录结构如下。

```text
~/IsaacLab-2.1.1/logs/rsl_rl/go2_air_d435i_ppo/<训练运行目录>/
├── model_1000.pt           # 上层导航训练检查点，编号以实际保存结果为准
└── export/
    ├── policy.onnx         # 上层 SRU 导航策略
    └── vae_encoder.onnx    # 冻结的深度编码器
```

工控机将校正后的 D435i 深度整帧缩放到 64×40，保持完整视场。可用 OpenCV 的 `INTER_NEAREST_EXACT` 做像素中心对齐的最近邻缩放。毫米编码的 ROS `16UC1` 图先乘 0.001 转为米，单位为米的 `32FC1` 直接使用。编码器接收 `float32[B,1,40,64]`，将无效和超量程深度置零，输出的 `mu[B,64,5,8]` 按通道、高、宽顺序展平。

导航输入依次为机身线速度 3、机身角速度 3、机身系重力方向 3、上次原始策略动作 3、机身系目标方向与对数距离 4，最后拼接深度特征。每次开始新任务时将 `h_in`、`c_in` 清零，随后在每步传回模型的 `h_out`、`c_out`。三维原始动作经过 `tanh`、逐轴速度缩放和低通滤波后才是给 Go2 高层接口的速度。实机使用 Go2 自带步态，通过工控机读取深度、里程计和 IMU 并发送速度。实机驱动接线及 ROS 推理节点属于工控机部署环节。

## 当前验证范围

- 在 Isaac Sim 4.5.0 和 Isaac Lab 2.1.1 中，GPU 上的 PPO、MDPO Dev 任务各用 16 个并行环境完成 2 轮训练，每个任务共 512 个导航步。完整地形的 PPO 任务在 CPU 上用 8 个环境完成 2 轮训练。8 GB 显卡加载完整地形时显存不足。
- 回放验证覆盖 48 维步态观测、12 个腿关节、64×40 深度输入、2576 维导航观测和 ONNX 导出。检查了首次重置和单个环境超时重置时的机器人位置与机身坐标系目标。短程检查点只用于验证训练和推理能运行，尚未评估导航成功率或实机效果。
- 配置使用通用 Go2 模型、平地步态和预计的 D435i 安装参数。正式训练前，按实物填写第 2 节的内参、安装位姿、负载和速度范围。若任务包含跨楼层导航，先验证步态能通过目标台阶，再把高度差加入成功判定。当前环境的到达判定以 `XY` 误差为准。[到达判定代码](../isaaclab_nav_task/navigation/mdp/terminations.py)
