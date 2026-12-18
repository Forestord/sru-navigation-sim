# SRU 仿真复现工作区

本仓库负责 Isaac Lab 场景、机器人、传感器、奖励和执行入口。配套的 `sru-navigation-learning` 负责网络和训练算法。两个仓库独立管理版本，默认位于同一父目录。先读 [README](README.md)、[环境记录](environment/README.md) 和 [服务器适配提示词](SERVER_SETUP_PROMPT.md)。

## 复现约定

- 使用 Go2 Air + D435i 单相机任务。默认 PPO，正式任务 ID 为 `Isaac-Nav-PPO-Go2-D435i-v0`。保留上游 SRU 结构、奖励和优化算法。
- 核对 `rsl_rl.__file__` 来自配套学习仓库。优先使用启动脚本设置的进程级路径，不卸载共享环境里的包。
- 用 `bash run.sh env` 记录目标环境并比较参考版本。服务器上的依赖调整应限定在项目环境内。记录变更原因和实际导入的版本。
- 使用 `bash run.sh assets` 准备缺失资源，再用 `bash run.sh check` 检查注册和冻结网络。最小训练用 `bash run.sh dev`。报告命令、实际训练步数和非空检查点路径，说明尚未验证的部分。
- 环境适配以最小验证为止。正式训练、系统驱动变更、发布和上传由使用者另行安排。

## 文件边界

`assets/`、`environment/server/`、`test-runs/`、`logs/` 只存放本机产物。保留上游 Git 已跟踪的资产和许可证。分享环境时避免包含凭据、个人路径及机器专属配置。
