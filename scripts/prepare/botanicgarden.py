#!/usr/bin/env python3
"""Turns a recording of BotanicGarden into a drive.

    python scripts/prepare/botanicgarden.py 1018_00_VLIO.bag gt_1018_00_qnew.bag --calibration calib_params/ \\
        --output drives/

The vehicle is an AgileX Scout. Used are the left grey camera, the lidar with 16 beams, the industrial inertial unit and
the wheel odometry: the topics /dalsa_gray/left/image_raw, /velodyne_points, /imu/data and /odom.

The second file holds the published poses of the lidar in the survey map, they are the true motion. The folder of the
calibration holds extrinsics/calib_chain.yaml and camera_intrinsics/dalsa_gray0_down.yaml of the data set.

The drive gets the name scout_1018_00_gray. All ten public recordings with these files belong to the test of the paper,
three of them only up to the moment in the table LAST_IMAGE.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import shared
from scipy.spatial.transform import Rotation

CAMERA, LIDAR, INERTIAL, WHEELS = "/dalsa_gray/left/image_raw", "/velodyne_points", "/imu/data", "/odom"
HALF_TRACK = 0.29
SECONDS = 1.5  # scans within this time of an image are drawn into it

# Three drives of the paper end here (seconds since 1970): 1005_00 after 98 %, 1006_01 after 29 % and 1018_00 after 75 %
# of the time that the published poses cover.
LAST_IMAGE = {"1005_00": 1664948899.53, "1006_01": 1665024835.21, "1018_00": 1666059932.66}

# Correction of the mounting for each recording, solved on the nine others.
MOUNTINGS = {
    "1005_00": shared.Mounting(lift=0.0122730, tilt=0.0746814, up=-0.0493520, left=0.298903),
    "1005_01": shared.Mounting(lift=0.0126015, tilt=0.0783621, up=-0.0465981, left=0.293484),
    "1005_05": shared.Mounting(lift=0.0123256, tilt=0.0791177, up=-0.0400998, left=0.295099),
    "1005_07": shared.Mounting(lift=0.0123436, tilt=0.0791179, up=-0.0518778, left=0.296751),
    "1006_01": shared.Mounting(lift=0.0123143, tilt=0.0782620, up=-0.0503964, left=0.291079),
    "1006_03": shared.Mounting(lift=0.0124903, tilt=0.0788842, up=-0.0497290, left=0.284390),
    "1008_01": shared.Mounting(lift=0.0121756, tilt=0.0717262, up=-0.0523749, left=0.296978),
    "1008_03": shared.Mounting(lift=0.0126954, tilt=0.0759814, up=-0.0523520, left=0.296161),
    "1018_00": shared.Mounting(lift=0.0125126, tilt=0.0783670, up=-0.0507617, left=0.295250),
    "1018_13": shared.Mounting(lift=0.0120632, tilt=0.0769763, up=-0.0507617, left=0.295601),
}


def matrix(text: str, key: str) -> np.ndarray:
    """4 x 4 matrix out of the file of the calibration."""
    data = re.search(rf"^{key}:.*?data:\s*\[(.*?)\]", text, re.DOTALL | re.MULTILINE).group(1)
    return np.array([float(x) for x in data.split(",")]).reshape(4, 4)


def read_lens(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Lens (3 x 3), distortion and width of the images."""
    values = {key: float(value) for key, value in re.findall(r"^\s*(\w+):\s*([-+\d.eE]+)\s*$", path.read_text(), re.M)}
    lens = np.array([[values["fx"], 0, values["cx"]], [0, values["fy"], values["cy"]], [0, 0, 1]])
    return lens, np.array([values[key] for key in ("k1", "k2", "p1", "p2")]), int(values["image_width"])


def read_poses(path: Path) -> np.ndarray:
    """Published poses of the lidar, rows of time, place and quaternion."""
    rows = []
    for _, message in shared.Bag(path).messages():
        p, q = message.pose.position, message.pose.orientation
        rows.append((shared.stamp(message), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    rows = np.array(rows)
    rows = rows[np.linalg.norm(rows[:, 4:], axis=1) > 0.5]
    return rows[np.r_[True, np.diff(rows[:, 0]) > 0]]


def read_recording(path: Path, undistort: tuple[np.ndarray, np.ndarray]) -> tuple[list, list, np.ndarray, np.ndarray]:
    """Images (time, coded bytes), scans (time, points in lidar axes), rows of the inertial unit and of the wheels.

    undistort: maps for cv2.remap() that make the finished images of 512 x 320 pixels.
    """
    images, scans, inertial, wheels = [], [], [], []
    for topic, message in shared.Bag(path).messages((CAMERA, LIDAR, INERTIAL, WHEELS)):
        time = shared.stamp(message)
        if topic == CAMERA:
            image = np.frombuffer(message.data, np.uint8).reshape(message.height, message.width)
            images.append((time, shared.jpeg(cv2.remap(image, *undistort, cv2.INTER_LINEAR))))
        elif topic == LIDAR:
            scans.append((time, shared.in_reach(*shared.read_cloud(message), 0.9, 60)[0]))
        elif topic == INERTIAL:
            inertial.append(shared.inertial_row(message))
        else:
            wheels.append(shared.odometry_row(message))
    inertial = np.array(sorted(inertial))
    return images, scans, inertial[np.r_[True, np.diff(inertial[:, 0]) > 0]], np.array(wheels)


def prepare(recording: Path, poses: Path, calibration: Path, sequence: str, out: Path) -> None:
    """Reads one recording and writes the drive. The axes of the vehicle are the ones of the inertial unit."""
    text = (calibration / "extrinsics" / "calib_chain.yaml").read_text()
    lidar, camera = matrix(text, "T_xsens_vlp16"), matrix(text, "T_xsens_gray0")
    full_lens, distortion, width = read_lens(calibration / "camera_intrinsics" / "dalsa_gray0_down.yaml")
    focal = 0.5 * (full_lens[0, 0] + full_lens[1, 1]) * shared.WIDTH / width
    lens = np.array([[focal, 0, shared.WIDTH / 2], [0, focal, shared.HEIGHT / 2], [0, 0, 1]])
    size = (shared.WIDTH, shared.HEIGHT)
    undistort = cv2.initUndistortRectifyMap(full_lens, distortion, None, lens, size, cv2.CV_32FC1)

    images, scans, inertial, wheels = read_recording(recording, undistort)
    print(f"{len(images)} images, {len(scans)} scans, {len(inertial)} inertial readings, {len(wheels)} of the wheels")
    given = read_poses(poses)
    true = shared.Course(given[:, 0], Rotation.from_quat(given[:, 4:]), given[:, 0], given[:, 1:4], lidar)
    first = max(given[0, 0], wheels[0, 0], inertial[0, 0], scans[0][0]) + 1.6
    last = min(given[-1, 0], wheels[-1, 0], inertial[-1, 0], scans[-1][0]) - 1.6
    last = min(last, LAST_IMAGE.get(sequence, last))
    images = [image for image in images if first < image[0] < last]
    times = np.array([image[0] for image in images])
    own, stood = shared.own_course(inertial, wheels, times[0], times[-1] + shared.GRID)

    scans = [scan for scan in scans if given[0, 0] <= scan[0] <= given[-1, 0]]
    scan_times = np.array([time for time, _ in scans])
    on_path = shared.pose(true.attitudes(scan_times), true.path(scan_times))
    scan_map = shared.ScanMap(scan_times, on_path, [shared.moved(points, lidar) for _, points in scans])
    vehicles = shared.pose(true.attitudes(times), true.path(times))
    drive = shared.DriveFile(out, lens, camera, MOUNTINGS.get(sequence))
    for (time, image), vehicle in zip(images, vehicles):
        depth = shared.scans_in_image(scan_map, time, vehicle @ camera, lens, nearest=1.0, seconds=SECONDS, deeper=1.12)
        drive.add(image, depth)
    drive.save(
        times,
        true=(vehicles[:, :3, :3], vehicles[:, :3, 3]),
        own=shared.beside_true(own, times, vehicles[0, :3, :3]),
        top=-matrix(text, "T_xsens_ground")[2, 3],
        track=HALF_TRACK,
        speed=np.interp(times, wheels[:, 0], wheels[:, 1]),
        still=stood,
    )


def main() -> None:
    """Makes the drive."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="<sequence>_VLIO.bag")
    parser.add_argument("poses", type=Path, help="gt_<sequence>_qnew.bag")
    parser.add_argument("--calibration", type=Path, required=True, help="folder calib_params")
    parser.add_argument("--output", type=Path, required=True, help="folder for the drives")
    args = parser.parse_args()
    sequence = args.recording.stem.removesuffix("_VLIO")
    prepare(args.recording, args.poses, args.calibration, sequence, args.output / f"scout_{sequence}_gray.npz")


if __name__ == "__main__":
    main()
