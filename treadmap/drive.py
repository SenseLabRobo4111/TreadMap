"""One recording in the open format: an .npz file per drive. docs/DATA.md explains every field of the file."""

from __future__ import annotations

import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data_sets import Vehicle, vehicle_of

WIDTH, HEIGHT = 512, 320  # pixels of every image and of every depth map
NEEDED = ("J", "Jo", "K", "Tc", "t", "Rv", "pv", "top")  # fields without which a file cannot be used


def map_array(path: str | Path, name: str) -> np.ndarray:
    """One array of an .npz file. It stays on the disk and is read piece by piece when it is used.

    Drives and depth maps have several GB. This needs a file without compression (np.savez). An array that is
    compressed is read into memory.
    """
    with zipfile.ZipFile(path) as archive:
        entry = archive.getinfo(name + ".npy")
    if entry.compress_type != zipfile.ZIP_STORED:
        with np.load(path) as data:
            return data[name]
    with open(path, "rb") as file:
        file.seek(entry.header_offset + 26)  # lengths of the file name and of the extra field in the zip header
        lengths = struct.unpack("<HH", file.read(4))
        file.seek(entry.header_offset + 30 + sum(lengths))
        old = np.lib.format.read_magic(file) == (1, 0)
        read_header = np.lib.format.read_array_header_1_0 if old else np.lib.format.read_array_header_2_0
        shape, columns_first, dtype = read_header(file)
        start = file.tell()
    if 0 in shape:
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode="r", offset=start, shape=shape, order="F" if columns_first else "C")


def driven_distance(path: np.ndarray) -> np.ndarray:
    """Length of a path from its first point to every point. path: n x 3, metres"""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def cameras_on_path(attitude: np.ndarray, path: np.ndarray, camera_in_vehicle: np.ndarray) -> np.ndarray:
    """Pose of the camera for every pose of the vehicle, n x 4 x 4, turns camera axes into the axes of the path."""
    vehicle = np.tile(np.eye(4), (len(path), 1, 1))
    vehicle[:, :3, :3], vehicle[:, :3, 3] = attitude, path
    return vehicle @ camera_in_vehicle


@dataclass(repr=False, eq=False)
class Drive:
    """One recording with n images.

    Axes of the vehicle: x forward, y left, z up. Axes of the camera: x right, y down, z forward. An attitude is a
    3 x 3 matrix that turns vehicle axes into fixed axes with z up. Lengths are in metres.

    `attitude`, `path` and `distance` come from the wheels and the inertial unit. The method uses nothing else of the
    motion. Everything that begins with `true` comes from the lidar. It is None in a recording without lidar and
    serves training and evaluation only.

    Drive.load() gives a drive as it is stored, motion.prepare() makes it ready for the method.
    """

    name: str
    times: np.ndarray  # n, seconds
    lens: np.ndarray  # 3 x 3, pixels
    camera_in_vehicle: np.ndarray  # 4 x 4, turns camera axes into vehicle axes
    origin_height: float  # from the ground up to the origin of the vehicle axes
    half_track: float  # from the middle of the vehicle to the middle of a wheel
    mounting_angle: float  # degrees, see data_sets.Vehicle
    wheel_scale: float  # see data_sets.Vehicle
    legs: bool  # a walking robot

    attitude: np.ndarray  # n x 3 x 3
    path: np.ndarray  # n x 3, origin of the vehicle axes
    distance: np.ndarray  # n, driven since the first image

    jpeg: np.ndarray  # bytes of all images, one after the other
    jpeg_start: np.ndarray  # n + 1, first byte of every image

    true_attitude: np.ndarray | None = None  # n x 3 x 3
    true_path: np.ndarray | None = None  # n x 3
    true_distance: np.ndarray | None = None  # n
    true_camera: np.ndarray | None = None  # n x 4 x 4, turns camera axes into the axes of the true path
    true_pixel: np.ndarray | None = None  # pixels with a lidar depth, row * WIDTH + column, all images
    true_range: np.ndarray | None = None  # their depth along the optical axis
    true_start: np.ndarray | None = None  # n + 1, first entry of every image

    satellite_path: np.ndarray | None = None  # n x 3, the true path if there is none
    doubtful: np.ndarray | None = None  # n, True where the true motion cannot be trusted
    next_doubtful: np.ndarray | None = None  # n, number of the next image where it cannot be trusted, n if none

    direction: np.ndarray | None = None  # n x 2, direction of travel in vehicle axes, degrees up and left

    @classmethod
    def load(cls, path: str | Path) -> Drive:
        """Reads a drive file. Images and lidar depth stay on the disk."""
        return read_drive(Path(path))

    def __len__(self) -> int:
        return len(self.times)

    def __repr__(self) -> str:
        return f"Drive({self.name}, {len(self)} images, {self.distance[-1]:.0f} m)"

    @property
    def up(self) -> np.ndarray:
        """Upward axis of the vehicle in camera axes."""
        return self.camera_in_vehicle[:3, :3].T @ np.array([0, 0, 1.0])

    @property
    def camera_height(self) -> float:
        """Height of the camera over the ground under the vehicle, along the upward axis of the vehicle."""
        return self.origin_height + self.camera_in_vehicle[2, 3]

    def image(self, i: int) -> np.ndarray:
        """Image i, HEIGHT x WIDTH x 3, red, green and blue from 0 to 255."""
        data = np.array(self.jpeg[self.jpeg_start[i] : self.jpeg_start[i + 1]])
        return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def true_depth(self, i: int) -> np.ndarray:
        """Lidar depth in image i, HEIGHT x WIDTH, along the optical axis. 0 where the lidar has no point."""
        depth = np.zeros(HEIGHT * WIDTH, np.float32)
        part = slice(self.true_start[i], self.true_start[i + 1])
        depth[self.true_pixel[part]] = self.true_range[part]
        return depth.reshape(HEIGHT, WIDTH)


def read_drive(path: Path) -> Drive:
    """The drive that is stored in a file, see Drive.load()."""
    with np.load(path) as file:
        missing = [key for key in NEEDED if key not in file.files]
        if missing:
            raise ValueError(f"{path} has no {', '.join(missing)}, see docs/DATA.md")
        data = {key: file[key] for key in file.files if key not in ("J", "Si", "Sd")}
    known = Vehicle() if "mounting_angle" in data else vehicle_of(path.stem)
    if known.half_track is None and "track" not in data:
        raise ValueError(f"{path} has no track, see docs/DATA.md")
    n, true_path, true_attitude = len(data["t"]), data.get("pg"), data.get("Rb")
    truth, lidar = true_path is not None, "So" in data
    return Drive(
        name=path.stem,
        times=data["t"],
        lens=data["K"].astype(np.float64),
        camera_in_vehicle=data["Tc"],
        origin_height=float(data["top"] if known.origin_height is None else known.origin_height),
        half_track=float(data["track"] if known.half_track is None else known.half_track),
        mounting_angle=float(data.get("mounting_angle", known.mounting_angle)),
        wheel_scale=float(data.get("wheel_scale", known.wheel_scale)),
        legs=bool(data.get("legs", known.legs)),
        attitude=data["Rv"],
        path=data["pv"],
        distance=driven_distance(data["pv"]),
        jpeg=map_array(path, "J"),
        jpeg_start=data["Jo"],
        true_attitude=true_attitude,
        true_path=true_path,
        true_distance=driven_distance(true_path) if truth else None,
        true_camera=cameras_on_path(true_attitude, true_path, data["Tc"]) if truth else None,
        true_pixel=map_array(path, "Si") if lidar else None,
        true_range=map_array(path, "Sd") if lidar else None,
        true_start=data.get("So"),
        satellite_path=data.get("pn", true_path),
        doubtful=data.get("bad", np.zeros(n, bool)),
        next_doubtful=np.full(n, n),
    )
