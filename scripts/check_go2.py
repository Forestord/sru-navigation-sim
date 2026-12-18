"""Check the real Go2 task, source roots and frozen networks without creating a physics scene."""
import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

try:
    import gymnasium as gym
    import torch

    import isaaclab_tasks  # noqa: F401
    import isaaclab_nav_task
    import rsl_rl
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: F401
    from rsl_rl.modules import ActorCriticSRU
    from rsl_rl.runners import OnPolicyRunner  # noqa: F401

    from isaaclab_nav_task.navigation.mdp.depth_utils.depth_noise_encoder import VAENet as DepthVAE
    from isaaclab_nav_task.navigation.mdp.heightscan_utils.heightscan_encoder import (
        HEIGHTSCAN_ENCODER_PATH, VAENet as HeightVAE,
    )

    for package, key in ((rsl_rl, "LEARNING_REPO"), (isaaclab_nav_task, "NAV_REPO")):
        path = Path(package.__file__).resolve()
        print("Using", path)
        if not path.is_relative_to(Path(os.environ[key]).resolve()):
            raise ImportError(f"Unexpected import of {package.__name__}. Check {key} and PYTHONPATH.")

    spec = gym.spec(args.task)
    cfg = spec.kwargs["env_cfg_entry_point"]()
    agent = spec.kwargs["rsl_rl_cfg_entry_point"]()
    camera = cfg.scene.raycast_camera
    grid = cfg.scene.terrain.terrain_generator
    print("Robot", cfg.scene.robot.spawn.usd_path)
    print("Camera", camera.prim_path, camera.offset.pos, camera.offset.rot)
    print("Terrain", grid.num_rows, grid.num_cols)
    print("Training", agent.policy.class_name, agent.algorithm.class_name, agent.max_iterations)
    if agent.policy.class_name != ActorCriticSRU.__name__ or agent.algorithm.class_name != args.task.split("-")[2]:
        raise RuntimeError("Wrong policy or algorithm registry entry")
    robot = Path(cfg.scene.robot.spawn.usd_path)
    if robot.is_absolute() and not robot.is_file():
        raise FileNotFoundError(robot)
    with torch.inference_mode():
        gait = torch.jit.load(cfg.actions.velocity_command.low_level_policy_file, map_location="cpu").eval()
        actions = gait(torch.zeros(2, 48))
        if actions.shape != (2, 12) or not torch.isfinite(actions).all():
            raise RuntimeError("Expected 12 finite joint actions per robot")
        for model, file, image, output in (
            (DepthVAE, cfg.depth_camera_config.depth_encoder_path, (40, 64), (5, 8)),
            (HeightVAE, HEIGHTSCAN_ENCODER_PATH, (51, 51), (7, 7)),
        ):
            net = model(64).eval()
            net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            features = net(torch.ones(1, 1, *image))
            if features.shape != (1, 64, *output) or not torch.isfinite(features).all():
                raise RuntimeError(f"Invalid encoder output from {file}")
            print("Encoder", file, tuple(features.shape))
    print("Torch", torch.__version__, "CUDA available", torch.cuda.is_available())
    print("PASS check (configuration and CPU network inference)")
finally:
    app.close()
