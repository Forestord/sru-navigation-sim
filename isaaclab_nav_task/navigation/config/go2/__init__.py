"""Gym tasks for a Go2 Air with a single D435i."""

import gymnasium as gym
from .agents import Go2NavMDPORunnerCfg, Go2NavPPORunnerCfg
from .navigation_env_cfg import Go2AirNavigationDevEnvCfg, Go2AirNavigationEnvCfg, Go2AirNavigationPlayEnvCfg

for algorithm, runner in (("PPO", Go2NavPPORunnerCfg), ("MDPO", Go2NavMDPORunnerCfg)):
    for suffix, env in (
        ("", Go2AirNavigationEnvCfg), ("-Dev", Go2AirNavigationDevEnvCfg), ("-Play", Go2AirNavigationPlayEnvCfg)
    ):
        gym.register(
            id=f"Isaac-Nav-{algorithm}-Go2-D435i{suffix}-v0",
            entry_point="isaaclab_nav_task.navigation:NavigationEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": env, "rsl_rl_cfg_entry_point": runner},
        )
