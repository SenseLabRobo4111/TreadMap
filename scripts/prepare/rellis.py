#!/usr/bin/env python3
"""Turns sequences of RELLIS-3D into drives.

    python scripts/prepare/rellis.py Rellis-3D/ --recordings bags/ --calibration calib_20261224c.yaml \\
        --sequences 00001 00003 00004 --output drives/

The vehicle is a Warthog with a Basler camera and an Ouster lidar. Needed are, for every sequence,
  Rellis-3D/<sequence>/pylon_camera_node/        the images
  Rellis-3D/<sequence>/times*.txt, poses*.txt    poses of the lidar at all sweeps and images (2026-12-24b)
  Rellis-3D/<sequence>/transforms.yaml           pose of the camera on the lidar (2026-12-24c)
  bags/<sequence>*.zip                           the recording ("Full-stack Merged data"), for the lidar, the wheels and
                                                 the inertial unit of the vehicle. It can stay packed. If it is
                                                 unpacked, the .bag file has to lie in the folder bags/<sequence>/

The images that are annotated in the data set are used, five per second. Their depth comes from the points of the lidar
in the recording, by the same rule as for GO and TAIL. The depth maps of the data set are not used. They come from a
stereo network, were pulled to the lidar afterwards, and are filled almost everywhere, also in the sky. docs/DATA.md
says more and lists the downloads.

The origin of the vehicle axes is the camera. The offset of the gyroscope is the median over all moments at which the
vehicle stands, also at the end of the recording.

Drives of the paper: 00001, 00003 and 00004 for the test, 00000 and 00002 for the validation.
"""

from __future__ import annotations

import argparse
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shared
import yaml
from scipy.spatial.transform import Rotation

LIDAR, INERTIAL, WHEELS = "/os1_cloud_node/points", "/imu/data_raw", "/warthog_velocity_controller/odom"
HALF_TRACK = 0.55
INERTIAL_LATE = 0.0269  # the time stamps of the inertial unit are late by this, seconds
WHEEL_SCALE = 1.023  # distance of the wheels over the true distance, from the sequences 00000 and 00002
INERTIAL_AHEAD = 0.19 + 0.0605  # from the middle of the vehicle to the inertial unit, metres
HALF_SWEEP = 0.05  # seconds from the start of a sweep until the lidar looks where the camera looks

# Two images give the distance of the ground without the lidar. To agree with them, the camera has to sit lower on the
# lidar than published, and the beams of the lidar have to point lower. Solved on the sequences 00000 and 00002.
CAMERA_LOWER = 0.0600  # metres
BEAMS_LOWER = np.radians(0.288)
PATH_LOWER = 0.056924  # metres, an earlier solution that the path of the camera still has. No step is 1 mm off by this
CAMERA_HEIGHT = 0.992  # of the camera over bare ground of the sequence 00000, metres

# Numbers of the annotated images, about every second one. They are also the ones with a depth map in the data set. With
# this list, neither the annotations nor the depth maps have to be downloaded.
ANNOTATED = {
    "00000": [*range(0, 600, 2), *range(599, 2398, 2)],
    "00001": [*range(0, 2318, 2), 2317, 2318],
    "00002": [*range(0, 600, 2), *range(599, 4146, 2)],
    "00003": [*range(0, 1800, 2)],
    "00004": [*range(0, 1798, 2)],
}


# ----------------------------------------------------------------------------------------------------------- recording


class PackedBag(shared.Bag):
    """A recording inside the .zip file in which it is downloaded, read from the beginning to the end.

    Unpacked, one recording has 31 to 62 GB.
    """

    BLOCK = 64 * 2**20  # bytes that are read from the disk in one go

    def __init__(self, path: Path) -> None:
        from rosbags.typesys import Stores, get_typestore

        self.path, self.types = path, get_typestore(Stores.ROS1_NOETIC)
        self.connections, self.chunks = {}, []

    def chunk_data(self, topics: tuple[str, ...], start: float, stop: float) -> Iterator[bytes]:
        """All chunks. They are not compressed on their own in this data set. The arguments make no difference."""
        with open(self.path, "rb", self.BLOCK) as disk, zipfile.ZipFile(disk) as archive:
            for name in archive.namelist():
                with archive.open(name) as file:
                    file.read(13)  # the line with which every recording begins
                    while record := shared.read_record(file):
                        if record[0]["op"][0] == self.CHUNK:
                            yield record[1]


def find_recording(folder: Path, sequence: str) -> list[shared.Bag]:
    """The recording of a sequence, packed or unpacked."""
    unpacked, packed = sorted((folder / sequence).rglob("*.bag")), sorted(folder.glob(f"{sequence}*.zip"))
    if not unpacked and len(packed) != 1:
        raise SystemExit(f"needs one recording of {sequence}, {folder / sequence}*.zip or {folder / sequence}/*.bag")
    return [shared.Bag(path) for path in unpacked] or [PackedBag(packed[0])]


def towards_camera(points: np.ndarray, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points of a sweep up to 30 degrees to both sides of -x of the lidar, along which the camera looks.

    The camera itself sees about 19 degrees to both sides. points, seconds: from shared.read_cloud().
    """
    distance = np.hypot(points[:, 0], points[:, 1])
    seen = (points[:, 0] < 0) & (np.abs(points[:, 1]) < 0.5 * distance) & (distance > 0.8)
    return points[seen], seconds[seen]


def read_recording(bags: list[shared.Bag]) -> tuple[list, np.ndarray, np.ndarray]:
    """Sweeps of the lidar (start, points, seconds since the start), and rows of the inertial unit and of the wheels.

    A row of the inertial unit holds the time, the turn rate and the acceleration in its own axes. A row of the wheels
    holds the time, the speed and the yaw rate.
    """
    sweeps, inertial, wheels = [], [], []
    for bag in bags:
        for topic, message in bag.messages((LIDAR, INERTIAL, WHEELS)):
            if topic == LIDAR:
                sweeps.append((shared.stamp(message), *towards_camera(*shared.read_cloud(message))))
            elif topic == INERTIAL:
                inertial.append(shared.inertial_row(message))
            else:
                wheels.append(shared.odometry_row(message))
    if not (sweeps and inertial and wheels):
        raise SystemExit(f"{bags[0].path} needs messages of {LIDAR}, {INERTIAL} and {WHEELS}")
    inertial, wheels = np.array(sorted(inertial)), np.array(sorted(wheels))
    inertial[:, 0] -= INERTIAL_LATE
    return sweeps, inertial, wheels


# --------------------------------------------------------------------------------------------------------------- motion


def own_attitude(inertial: np.ndarray, wheels: np.ndarray) -> Rotation:
    """Attitude of the inertial unit, levelled by gravity."""
    times, turn_rate, push = inertial[:, 0], inertial[:, 1:4], inertial[:, 4:7]
    speed = np.interp(times, wheels[:, 0], np.abs(wheels[:, 1]) + np.abs(wheels[:, 2]))
    offset = np.median(turn_rate[speed < 0.01], 0) if (speed < 0.01).sum() > 40 else np.zeros(3)
    strength = np.linalg.norm(push, axis=1)
    first = push[:60].mean(0)
    attitude = [Rotation.align_vectors([shared.UP], [first / np.linalg.norm(first)])[0].as_matrix()]
    for i in range(1, len(times)):
        pull = np.zeros(3)
        if abs(strength[i] - 9.81) < 1.2:
            pull = np.cross(push[i] / strength[i], attitude[-1][2])
        rate = 0.5 * (turn_rate[i] + turn_rate[i - 1]) - offset + 0.02 * pull
        attitude.append(shared.turned(attitude[-1], rate * (times[i] - times[i - 1])))
    return Rotation.from_matrix(np.array(attitude))


def lidar_course(folder: Path) -> shared.Course:
    """True course of the lidar, from its poses at the start and in the middle of all sweeps and at all images."""
    parts = ("", "_mid", "_image")
    times = np.concatenate([np.loadtxt(folder / f"times{part}.txt") for part in parts])
    poses = np.concatenate([np.loadtxt(folder / f"poses{part}.txt").reshape(-1, 3, 4) for part in parts])
    order = np.argsort(times, kind="stable")
    times, poses = times[order], poses[order]
    new = np.r_[True, np.diff(times) > 1e-4]
    times, poses = times[new], poses[new]
    return shared.Course(times, Rotation.from_matrix(poses[:, :, :3]), times, poses[:, :, 3])


def published_cameras(folder: Path) -> np.ndarray:
    """Pose of the camera at every image, n x 4 x 4, in the axes of the true path, without a correction."""
    link = yaml.safe_load((folder / "transforms.yaml").read_text())["os1_cloud_node-pylon_camera_node"]
    on_lidar = shared.pose(
        Rotation.from_quat([link["q"][k] for k in "xyzw"]).as_matrix(), np.array([link["t"][k] for k in "xyz"])
    )
    lidar = np.loadtxt(folder / "poses_image.txt").reshape(-1, 3, 4)
    return shared.pose(lidar[:, :, :3], lidar[:, :, 3]) @ on_lidar


def vehicle_axes(camera: np.ndarray) -> np.ndarray:
    """Pose of the camera in the vehicle, 4 x 4. camera: its pose on the lidar.

    The origin is the camera, z is the z axis of the lidar, x is where the camera looks.
    """
    up = camera[:3, :3].T @ shared.UP
    ahead = np.array([0, 0, 1.0]) - up[2] * up
    ahead /= np.linalg.norm(ahead)
    return shared.pose(np.stack([ahead, np.cross(up, ahead), up]), np.zeros(3))


def level_axes(up: np.ndarray) -> np.ndarray:
    """Turn (3 x 3) into axes whose z is the given upward direction."""
    side = np.cross(up, [1, 0, 0])
    side /= np.linalg.norm(side)
    return np.stack([np.cross(side, up), side, up])


def true_motion(cameras: np.ndarray, camera_in_vehicle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """True attitudes (n x 3 x 3) and path (n x 3) of the vehicle in level axes. cameras: true poses, n x 4 x 4."""
    up = np.mean(cameras[:, :3, :3] @ camera_in_vehicle[2, :3], 0)
    level = level_axes(up / np.linalg.norm(up))
    return level @ cameras[:, :3, :3] @ camera_in_vehicle[:3, :3].T, cameras[:, :3, 3] @ level.T


def own_course(
    inertial: np.ndarray, wheels: np.ndarray, vehicle_in_unit: np.ndarray, start: float, end: float
) -> shared.Course:
    """Course of the vehicle from the wheels and the inertial unit, rows as in read_recording().

    vehicle_in_unit: pose of the vehicle axes in the axes of the inertial unit, 4 x 4. The way begins at the time start.
    """
    from_middle = vehicle_in_unit.copy()  # the wheels move the middle of the vehicle
    from_middle[0, 3] += INERTIAL_AHEAD
    wheels = wheels / [1, WHEEL_SCALE, 1]
    own = shared.along_axis(inertial[:, 0], own_attitude(inertial, wheels), wheels, start, end)
    own.sensor = np.linalg.inv(from_middle)
    return own


# ---------------------------------------------------------------------------------------------------------------- lidar


def on_path(start: float, points: np.ndarray, seconds: np.ndarray, lidar: shared.Course) -> np.ndarray:
    """Points of one sweep in the axes of the true path, each at its own time, in steps of 2 ms.

    lidar: its true course. The other arguments as in read_recording().
    """
    points = points.astype(np.float64)
    points[:, 2] -= BEAMS_LOWER * np.hypot(points[:, 0], points[:, 1])
    steps, step = np.unique(np.floor(seconds.astype(np.float64) / 0.002), return_inverse=True)
    times = start + (steps + 0.5) * 0.002
    return np.einsum("nij,nj->ni", lidar.attitudes(times)[step], points) + lidar.path(times)[step]


class SweepMap:
    """All sweeps of the lidar in the axes of the true path."""

    def __init__(self, sweeps: list, lidar: shared.Course) -> None:
        """sweeps: from read_recording(). lidar: its true course."""
        sweeps = [sweep for sweep in sweeps if lidar.first - HALF_SWEEP < sweep[0] < lidar.last]  # the path is known
        self.times = np.array([start for start, _, _ in sweeps]) + HALF_SWEEP  # they pass the view of the camera
        self.points = [on_path(*sweep, lidar) for sweep in sweeps]

    def depth(self, time: float, camera: np.ndarray, lens: np.ndarray) -> np.ndarray:
        """Depth map (320 x 512) of all sweeps within about a second of an image, by the same rule as for GO and TAIL.

        camera: its published pose at this time, in the axes of the true path.
        """
        near = np.flatnonzero(np.abs(self.times - time) < 1.05)
        points = np.concatenate([self.points[i] for i in near])
        points = (points - camera[:3, 3]) @ camera[:3, :3] - [0, CAMERA_LOWER, 0]
        return shared.lidar_image(points, lens, nearest=0.8, window=7, deeper=1.1)


# ------------------------------------------------------------------------------------------------------------ the drive


def prepare(sequence: str, data: Path, bags: list[shared.Bag], calibration: dict, out: Path) -> None:
    """Reads one sequence and writes the drive."""
    folder, used = data / sequence, np.array(ANNOTATED[sequence])
    all_times = np.loadtxt(folder / "times_image.txt")
    times = all_times[used]
    files = sorted((folder / "pylon_camera_node").iterdir())
    lens, distortion = (np.array(calibration["cameras"]["pylon_camera"][key]) for key in ("K", "dist"))
    height, width = cv2.imread(str(files[0])).shape[:2]
    small_image = shared.SmallImages(lens, distortion, (width, height), first_pixel=0)

    camera = np.array(calibration["transforms_T_anchor_sensor_by_sequence"][sequence]["pylon_camera"])
    unit = np.array(calibration["transforms_T_anchor_sensor"]["warthog_imu"])
    camera_in_vehicle, lower = vehicle_axes(camera), shared.pose(np.eye(3), np.array([0, PATH_LOWER, 0]))
    vehicle_in_unit = np.linalg.inv(unit) @ camera @ lower @ np.linalg.inv(camera_in_vehicle)
    cameras, lidar = published_cameras(folder), lidar_course(folder)
    attitude, path = true_motion(cameras @ lower, camera_in_vehicle)
    true = attitude[used], path[used]

    print(f"{sequence}: reading the recording, this takes some minutes")
    sweeps, inertial, wheels = read_recording(bags)
    print(f"{len(used)} images, {len(sweeps)} sweeps, {len(inertial)} inertial readings, {len(wheels)} of the wheels")
    if not sweeps[0][0] - 1 < times[0] < times[-1] < sweeps[-1][0] + 1:
        raise SystemExit("the recording does not cover all images, is the file complete?")
    scans = SweepMap(sweeps, lidar)
    own = own_course(inertial, wheels, vehicle_in_unit, all_times[0], all_times[-1] + 0.021)
    attitude, path = own.attitudes(times), own.path(times)
    turn = true[0][0] @ attitude[0].T
    path = (path - path[0]) @ turn.T

    drive = shared.DriveFile(out, small_image.lens, camera_in_vehicle)
    with ThreadPoolExecutor(8) as pool:
        images = pool.map(lambda i: small_image(cv2.imread(str(files[i]))), used)
        for i, image in zip(used, images):
            drive.add(image, scans.depth(all_times[i], cameras[i], drive.lens))
    speed = np.gradient(shared.driven_distance(path), times)
    drive.save(times, own=(turn @ attitude, path), true=true, top=CAMERA_HEIGHT, track=HALF_TRACK, speed=speed)


def main() -> None:
    """Makes one drive of every sequence."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="folder Rellis-3D of the data set, everything unpacked")
    parser.add_argument("--recordings", type=Path, required=True, help="folder with the recordings")
    parser.add_argument("--calibration", type=Path, required=True, help="calib_20261224c.yaml")
    parser.add_argument("--sequences", nargs="+", default=list(ANNOTATED), choices=list(ANNOTATED), metavar="NUMBER")
    parser.add_argument("--output", type=Path, required=True, help="folder for the drives")
    args = parser.parse_args()
    calibration = yaml.safe_load(args.calibration.read_text())
    recordings = {sequence: find_recording(args.recordings, sequence) for sequence in args.sequences}
    for sequence, bags in recordings.items():
        prepare(sequence, args.data, bags, calibration, args.output / f"rellis_{sequence}.npz")


if __name__ == "__main__":
    main()
