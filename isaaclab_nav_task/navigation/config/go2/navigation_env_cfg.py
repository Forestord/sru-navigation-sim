"""SRU navigation with a legged Go2 and one forward-looking RealSense D435i."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from isaaclab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import patterns
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

import isaaclab_nav_task.navigation.mdp as mdp
from isaaclab_nav_task.navigation.assets import ISAACLAB_NAV_TASKS_ASSETS_DIR
from isaaclab_nav_task.navigation.mdp.depth_utils.camera_config import CameraConfig
from isaaclab_nav_task.navigation.navigation_env_cfg import EventCfg, NavigationEnvCfg
from .hardware import Go2Hardware


@configclass
class Go2EventsCfg(EventCfg):
    payload: EventTermCfg | None = None


@configclass
class Go2AirNavigationEnvCfg(NavigationEnvCfg):
    events: Go2EventsCfg = Go2EventsCfg()
    depth_camera_config: CameraConfig | None = None

    def __post_init__(self):
        super().__post_init__()
        hardware = Go2Hardware.load()
        policies = Path(ISAACLAB_NAV_TASKS_ASSETS_DIR) / "Policies"

        # Use the same asset, native joint order, offsets and scale as the exported flat gait.
        gait = UnitreeGo2FlatEnvCfg()
        self.scene.robot = gait.scene.robot
        # The normal reset events run before the navigation command samples the new origin.
        self.events.reset_base.mode = "reset_at_spawn"
        self.events.reset_robot_joints = gait.events.reset_robot_joints
        robot_base = "{ENV_REGEX_NS}/Robot/base"
        self.scene.height_scanner_critic.prim_path = robot_base
        self.rewards.joint_acc_l2_joint.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[".*"])
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["base", ".*_hip", ".*_thigh"]
        )
        if hardware.payload_mass_kg:
            self.events.payload = EventTermCfg(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                    "operation": "add",
                    "mass_distribution_params": (hardware.payload_mass_kg, hardware.payload_mass_kg),
                },
            )

        action = self.actions.velocity_command
        gait_file = os.environ.get("SRU_GO2_LOCOMOTION_POLICY", policies / "locomotion" / "go2" / "policy.pt")
        action.low_level_policy_file = str(Path(gait_file).expanduser().resolve())
        action.low_level_position_action = gait.actions.joint_pos
        action.low_level_velocity_action = None
        action.low_level_decimation = gait.decimation
        action.policy_scaling = list(hardware.velocity_limits)
        self.events.randomize_action_scale.params.update(
            scale_range_x=(0.8, 1.0), scale_range_theta=(0.8, 1.0),
            scale_range_xb=0.0, scale_range_yb=0.0, scale_range_thetab=0.0,
        )
        # Keep all stock observation terms in order, feeding in the navigator's command and the gait's own action.
        low_level = gait.observations.policy
        low_level.velocity_commands = ObservationTermCfg(
            func=mdp.generated_actions, params={"action_name": "velocity_command"}
        )
        low_level.actions = ObservationTermCfg(
            func=mdp.last_low_level_action, params={"action_term": "velocity_command"}
        )
        low_level.enable_corruption = False
        self.observations.low_level_policy = low_level

        width, height = 64, 40  # (64, 5, 8) spatial features for ActorCriticSRU
        matrix = hardware.ray_intrinsics(width, height)
        camera = self.scene.raycast_camera
        camera.prim_path = robot_base
        camera.pattern_cfg = patterns.PinholeCameraPatternCfg.from_intrinsic_matrix(
            matrix, width=width, height=height, focal_length=1.0
        )
        camera.offset.pos = tuple(hardware.mount_xyz_m)
        rpy = torch.deg2rad(torch.tensor(hardware.mount_rpy_deg, dtype=torch.float32))
        camera.offset.rot = tuple(quat_from_euler_xyz(*rpy).tolist())  # w, x, y, z
        camera.offset.convention = "world"  # x forward, y left, z up
        camera.max_distance = hardware.depth_range_m[1]
        camera.depth_clipping_behavior = "zero"
        roll, pitch, yaw = hardware.angle_jitter_deg
        self.events.randomize_camera_height.params.update(
            height_range=hardware.position_jitter_m, roll_angle_range=roll, pitch_angle_range=pitch, yaw_angle_range=yaw,
        )
        vae_file = os.environ.get("SRU_GO2_DEPTH_ENCODER", policies / "depth_encoder" / "vae_pretrain_new.pth")
        self.depth_camera_config = CameraConfig(
            focal_length=matrix[0], baseline=hardware.baseline_m, resolution=(width, height),
            min_depth=hardware.depth_range_m[0], max_depth=hardware.depth_range_m[1],
            depth_encoder_path=str(Path(vae_file).expanduser().resolve()),
        )
        for group, noisy in ((self.observations.policy, True), (self.observations.critic, False)):
            group.depth_image = ObservationTermCfg(
                func=mdp.depth_features, params={"sensor_cfg": SceneEntityCfg("raycast_camera"), "noisy": noisy}
            )


@configclass
class Go2AirNavigationDevEnvCfg(Go2AirNavigationEnvCfg):
    """Small training scene for an initial rollout with full camera randomization."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.terrain.max_init_terrain_level = 1
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 2


@configclass
class Go2AirNavigationPlayEnvCfg(Go2AirNavigationEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 2
        self.events.push_robot = None
        self.events.randomize_camera_height = None  # evaluate the configured mount
        self.events.randomize_action_scale = None
        self.events.randomize_low_pass_filter_alpha = None
        self.observations.policy.enable_corruption = False
        # These terms inject noise and latency independently of Isaac Lab's corruption flag.
        self.observations.policy.depth_image.params["noisy"] = False
        self.delay_cfg.enabled = False
