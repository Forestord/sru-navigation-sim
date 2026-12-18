# 复现环境和版本对照

本次验证使用 Linux x86-64、Python 3.10、独立安装的 Isaac Sim 4.5.0 和 Isaac Lab 2.1.1。版本对照以 [system_info.txt](system_info.txt) 为准。文件中的两个 HEAD 是整理前的上游基点，仿真部分还包含本仓库的 Go2 适配。记录自己的实验时请另存实际两个 Git 提交号。

| 文件 | 用途 |
| --- | --- |
| [requirements.txt](requirements.txt) | 已有 Isaac Lab 环境下的任务依赖。安装前检查缺项和冲突。 |
| [requirements_local.txt](requirements_local.txt) | 在本机 Isaac Python 中按导入优先级采集的包版本，用于比对。包含 Kit 内置包和特定 GPU 构建版本，请勿整表安装。 |
| [system_info.txt](system_info.txt) | 操作系统、解释器、GPU、驱动、CUDA 工具包、PyTorch CUDA 运行时和源码基点。 |
| `server/` | 目标机器的同名记录，默认由 Git 忽略。 |

本机 `nvcc` 显示的 CUDA 工具包为 12.8，PyTorch 使用的 CUDA 运行时为 11.8。对照时请分开看这两项，并用目标解释器的 `CUDA available` 核对 PyTorch 能否访问 GPU。

## 选择解释器

在仿真仓库根目录运行。启动器按以下次序选用 Python。

1. 若显式设置 `ISAAC_PYTHON`，使用该可执行文件，例如独立安装的 Isaac Sim 的 `python.sh`。
2. 若设置 `ISAACLAB_PATH`，使用该目录中的 `isaaclab.sh -p`。同时将其 `source/` 中的 Isaac Lab 扩展加入当前进程搜索路径。
3. 其他情况下使用当前环境中的 `python3`，适用于已激活的 Conda 或 venv 环境。

可用下面的方式指定不在默认位置的源码。请替换示例目录。若使用独立安装，请沿用能运行 Isaac Lab 示例的环境配置，包括本地额外依赖的搜索路径。

```bash
export ISAACLAB_PATH="$HOME/IsaacLab-2.1.1"
export LEARNING_REPO="$HOME/SRU/sru-navigation-learning"
bash run.sh env
diff -u environment/system_info.txt environment/server/system_info.txt
diff -u environment/requirements_local.txt environment/server/requirements_local.txt
```

有差异时 `diff` 返回 1，仅表示两份文件不同。保持目标机器上可工作的 PyTorch 与 torchvision 组合。优先检查 Python 3.10、NumPy 1.x、两项 Isaac 版本及 CUDA 可用性。独立安装时，Isaac Sim 和 Isaac Lab 可能不在 pip 软件包列表里，脚本还会查找其发行目录下的 VERSION。必要时在独立环境中用同一个解释器补齐依赖，例如 `"$ISAACLAB_PATH/isaaclab.sh" -p -m pip install -r environment/requirements.txt`。安装前可加 `--dry-run` 查看变更。无需替换全局的 RSL-RL 包。新装环境参照 [Isaac Lab 2.1.1 安装说明](https://isaac-sim.github.io/IsaacLab/v2.1.1/source/setup/quickstart.html)。

## 路径及资源

- `LEARNING_REPO` 默认指向同级的 `sru-navigation-learning`，启动器让该仓库优先于普通的 `rsl_rl` 安装包。
- `SRU_ASSET_ROOT` 默认使用仿真仓库根目录的 `assets/`。用 `bash run.sh assets` 获取外部文件，需要 curl 和 PyTorch。脚本只在显式调用时下载，已有步态保留。来源、校验值及步态导出见 [prepare_go2_assets.py](../scripts/prepare_go2_assets.py)。
- 离线运行可从已准备好的机器复制整个 `assets/`，其中包括 `go2_flat_policy.pt`、`Isaac/IsaacLab/Robots/Unitree/Go2/` 和 `Isaac/Props/UIElements/arrow_x.usd`。使用本地资源根目录时，未下载的显示材质可能产生警告。默认任务使用射线深度。
- `SRU_GO2_LOCOMOTION_POLICY` 可指定自己的平地步态。`SRU_GO2_CONFIG` 可指定完整硬件 YAML。`SRU_GO2_DEPTH_ENCODER` 可指定自有的同结构深度编码器。使用绝对路径。默认硬件配置与两个编码器已在仿真仓库中。
- `SIM_DEVICE` 默认值为 `cuda:0`，`AGENT_DEVICE` 默认跟随它。使用 CPU 仿真时可单独指定学习设备。对比实验应记录两个设备及并行数。

## 验证及记录

`bash run.sh check` 检查源码来源、任务和步态、深度、高程编码器。确认 `PASS check` 后，用 `bash run.sh dev` 核对实际采样、更新和检查点。输出 `PASS dev` 时检查对应运行目录中的 `params/` 与 `model_1.pt`。对照实验还应保留硬件配置、两个仓库的提交和本次启动命令。每次新建复现环境时运行 `bash run.sh env` 刷新版本清单。

### 本机复现结果

在独立目录中还原两个仓库的 Git 文件，另行准备并校验 Go2 外部资源，使用上表中的本机环境验证。

| 检查 | 结果 |
| --- | --- |
| 学习仓库 `python -m pytest -q tests` | 7 项通过。 |
| 仿真仓库 `bash run.sh check` | 两个包均从还原目录导入。PPO 正式任务已注册，步态和两个编码器通过 CPU 前向检查。 |
| 仿真仓库 `SIM_DEVICE=cpu bash run.sh dev` | 16 个环境，每轮 16 步，共 2 轮、512 步，生成非空的 `model_1.pt`。 |

运行时出现 PhysX 材质查询警告 `getMaterialFromInternalFaceIndex` 和 USD 着色器解析警告。两轮采样、更新及保存均完成。本次验证仅覆盖小地形上的短程流程，未评估完整地形的显存需求、长程收敛或实机效果。
