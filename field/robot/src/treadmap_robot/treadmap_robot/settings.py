"""Reads config/robot.yaml. All programs take their values from this one file."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


def config_file(name: str = "robot.yaml") -> Path:
    """The file in the folder of TREADMAP_CONFIG, else the one in $ROBOT/src, which people edit, else the installed one."""
    if os.environ.get("TREADMAP_CONFIG"):
        return Path(os.environ["TREADMAP_CONFIG"]) / name
    edited = Path(os.environ.get("ROBOT", "/nowhere")) / "src/treadmap_robot/config" / name
    if edited.exists():
        return edited
    try:
        from ament_index_python.packages import get_package_share_directory

        path = Path(get_package_share_directory("treadmap_robot")) / "config" / name
        if path.exists():
            return path
    except Exception:  # without ROS, as in the tests
        pass
    return Path(__file__).resolve().parents[1] / "config" / name


def pose(rows) -> np.ndarray:
    """4 x 4 matrix from three rows of four numbers, with an exact rotation."""
    out = np.eye(4)
    out[:3] = np.array(rows, float)
    u, _, v = np.linalg.svd(out[:3, :3])
    out[:3, :3] = u @ v
    return out


class Settings:
    """Values by name: settings.guard.tilt"""

    def __init__(self, path: str | Path | None = None, **changes):
        """changes: other values, for example guard=dict(tilt=30). Only the tests use this."""
        self.path = Path(path) if path else config_file()
        text = self.path.read_text()
        self.fingerprint = hashlib.md5(text.encode()).hexdigest()[:8]
        raw = yaml.safe_load(text)
        for part, values in (raw.pop("instead", None) or {}).items():  # other values for another computer
            unknown = set(values) - set(raw[part])
            if unknown:
                raise KeyError(f"unknown values in {part}: {', '.join(sorted(unknown))}")
            raw[part].update(values)
        for part, values in changes.items():
            unknown = set(values) - set(raw[part])
            if unknown:
                raise KeyError(f"unknown values in {part}: {', '.join(sorted(unknown))}")
            raw[part].update(values)
        self.raw = raw
        for part, values in raw.items():
            setattr(self, part, SimpleNamespace(**values))
        self.camera = pose(self.sensors.camera_in_vehicle)
        self.lidar = pose(self.sensors.lidar_in_vehicle)
        unit = np.array(self.sensors.imu_in_vehicle, float)
        u, _, v = np.linalg.svd(unit)
        self.imu = u @ v
