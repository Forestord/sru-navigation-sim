"""Go2 Air hardware settings and rectified D435i image geometry."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


@dataclass
class Go2Hardware:
    depth_size: list[int]
    intrinsics: list[float]
    baseline_m: float
    depth_range_m: list[float]
    mount_xyz_m: list[float]
    mount_rpy_deg: list[float]
    position_jitter_m: float
    angle_jitter_deg: list[float]
    velocity_limits: list[float]
    payload_mass_kg: float

    @classmethod
    def load(cls) -> Go2Hardware:
        path = Path(os.environ.get("SRU_GO2_CONFIG", Path(__file__).with_name("hardware.yaml"))).expanduser()
        with path.open(encoding="utf-8") as stream:
            cfg = cls(**yaml.safe_load(stream))
        for name, size in (
            ("depth_size", 2), ("intrinsics", 4), ("depth_range_m", 2),
            ("mount_xyz_m", 3), ("mount_rpy_deg", 3), ("angle_jitter_deg", 3), ("velocity_limits", 3),
        ):
            values = getattr(cfg, name)
            if len(values) != size or not all(isfinite(x) for x in values):
                raise ValueError(f"{path}: {name} must contain {size} finite numbers")
        if not all(isinstance(x, int) and x > 0 for x in cfg.depth_size):
            raise ValueError(f"{path}: depth_size must be positive integer pixel dimensions")
        if min(cfg.intrinsics[:2]) <= 0 or not (0 < cfg.depth_range_m[0] < cfg.depth_range_m[1]):
            raise ValueError(f"{path}: expected positive focal lengths and 0 < min_depth < max_depth")
        if not (isfinite(cfg.baseline_m) and cfg.baseline_m > 0 and min(cfg.velocity_limits) > 0):
            raise ValueError(f"{path}: baseline_m and velocity_limits must be positive")
        if not all(isfinite(x) and x >= 0 for x in (*cfg.angle_jitter_deg, cfg.position_jitter_m, cfg.payload_mass_kg)):
            raise ValueError(f"{path}: mount jitter and payload mass must be non-negative")
        return cfg

    def ray_intrinsics(self, width: int, height: int) -> list[float]:
        """Resize the entire rectified depth frame. Isaac rays use half-integer pixel centres."""
        sx, sy = width / self.depth_size[0], height / self.depth_size[1]
        fx, fy, cx, cy = self.intrinsics
        return [
            sx * fx, 0.0, sx * (cx + 0.5),
            0.0, sy * fy, sy * (cy + 0.5),
            0.0, 0.0, 1.0,
        ]
