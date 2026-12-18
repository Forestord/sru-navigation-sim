"""Use the published single-camera SRU architecture with separate Go2 training logs."""

from isaaclab.utils import configclass
from ..b2w.agents.rsl_rl_cfg import B2WNavMDPORunnerCfg, B2WNavPPORunnerCfg


@configclass
class Go2NavPPORunnerCfg(B2WNavPPORunnerCfg):
    experiment_name = "go2_air_d435i_ppo"
    logger = "tensorboard"
    wandb_project = "go2_air_d435i"


@configclass
class Go2NavMDPORunnerCfg(B2WNavMDPORunnerCfg):
    experiment_name = "go2_air_d435i_mdpo"
    logger = "tensorboard"
    wandb_project = "go2_air_d435i"
