#!/usr/bin/env python3
"""Turns a beach recording of TAIL into a drive.

    python scripts/prepare/tail.py 7-wheel-wk.bag GT_pose.txt --calibration calibration/ --name tail_c --output drives/

The recordings on wheels were made with an AgileX Scout, a Hikvision camera and an Ouster lidar. Used are the topics
/right_camera/image/compressed, /ouster/points, /imu/data and /odom.

GT_pose.txt holds the poses that belong to the recording (time, place, quaternion of the inertial unit), they are the
true motion. The folder of the calibration holds the files extrinsics.yaml and hik_right.yaml of the data set.

Drives of the paper: tail_a = 3-wheel-shl, tail_b = 8-wheel-wk and tail_c = 7-wheel-wk for the test, tail_cal =
2-wheel-shl for the validation. The name of the drive picks the numbers that were measured with the images.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import shared
from scipy.spatial.transform import Rotation

CAMERA, LIDAR, INERTIAL, WHEELS = "/right_camera/image/compressed", "/ouster/points", "/imu/data", "/odom"
ORIGIN_HEIGHT = -0.109  # from the ground up to the axes of the wheel odometry, from the sand beside the wheels
HALF_TRACK = 0.245
VEHICLE = ((-0.75, 0.65), (-0.42, 0.42), (-0.02, 1.6))  # box around the vehicle itself, vehicle axes
BESIDE = (0.8, 0.45, 0.9, -0.5, 0.35)  # where the ground beside the wheels is looked for


@dataclass(frozen=True)
class Recording:
    """What was measured with the images."""

    slide: float  # degrees that the vehicle drives to the right of where it points, on the slope of the beach
    mounting: shared.Mounting  # solved on another drive of the same beach


FIRST_BEACH = shared.Mounting(lift=0.0166611, tilt=0.762258, up=0.246245, left=-0.978257)
DRIVES = {
    "tail_a": Recording(-3.66, FIRST_BEACH),
    "tail_b": Recording(-1.74, shared.Mounting(lift=0.0399302, tilt=0.416390, up=-0.033807, left=1.321386)),
    "tail_c": Recording(1.92, shared.Mounting(lift=0.0334712, tilt=0.383230, up=0.197872, left=0.374321)),
    "tail_cal": Recording(-4.28, FIRST_BEACH),
}


def numbers(text: str, key: str) -> np.ndarray:
    """The list of numbers in square brackets that follows a key."""
    part = text[text.index(key + ":") :]
    return np.array([float(x) for x in re.split(r"[,\s]+", part[part.index("[") + 1 : part.index("]")]) if x])


def read_sensors(folder: Path) -> dict[str, np.ndarray]:
    """Poses of the lidar, the camera and the inertial unit in the axes of the wheel odometry, 4 x 4."""
    text = (folder / "extrinsics.yaml").read_text()
    wheels_lidar, lidar_camera, camera_inertial = (
        numbers(text, key).reshape(4, 4) for key in ("T_WheelOdom2Lidar", "T_Lidar2Hikright", "T_Hikright2Imu")
    )
    lidar = np.linalg.inv(wheels_lidar)
    camera = lidar @ np.linalg.inv(lidar_camera)
    return dict(lidar=lidar, camera=camera, inertial=camera @ np.linalg.inv(camera_inertial))


def read_recording(path: Path) -> tuple[list, list, np.ndarray, np.ndarray]:
    """Images (time, coded bytes), scans (time, points, seconds), and rows of the inertial unit and the wheels.

    One image is kept every 0.2 s.
    """
    images, scans, inertial, wheels = [], [], [], []
    for topic, message in shared.Bag(path).messages((CAMERA, LIDAR, INERTIAL, WHEELS)):
        time = shared.stamp(message)
        if topic == CAMERA:
            if not images or time - images[-1][0] > 0.19:
                images.append((time, bytes(message.data)))
        elif topic == LIDAR:
            scans.append((time, *shared.in_reach(*shared.read_cloud(message), 0.6, 70)))
        elif topic == INERTIAL:
            inertial.append(shared.inertial_row(message))
        else:
            wheels.append(shared.odometry_row(message))
    inertial, wheels = np.array(sorted(inertial)), np.array(sorted(wheels))
    return images, scans, inertial[np.r_[True, np.diff(inertial[:, 0]) > 0]], wheels


def true_course(poses: np.ndarray, inertial: np.ndarray, slide: float) -> shared.Course:
    """Course of the vehicle from the given poses of the inertial unit (rows of time, place, quaternion).

    inertial: pose of the unit in the vehicle. slide: see Recording. The heading of the given poses is off by some
    degrees. They are turned about the vertical so that the vehicle drives where the images say.
    """
    poses = poses[np.r_[True, np.diff(poses[:, 0]) > 0]]
    times, places, given = poses[:, 0], poses[:, 1:4], Rotation.from_quat(poses[:, 4:8])
    course = shared.Course(times, given, times, places, inertial)
    at = np.arange(times[0] + 1, times[-1] - 1, 0.1)
    path, ahead = course.path(at), course.attitudes(at)[5:-5, :, 0]
    step = path[10:] - path[:-10]
    drives = np.linalg.norm(step[:, :2], axis=1) > 0.35
    off = np.arctan2(step[drives, 1], step[drives, 0]) - np.arctan2(ahead[drives, 1], ahead[drives, 0])
    off = float(np.median(np.angle(np.exp(1j * off)))) + np.radians(slide)
    print(f"heading of the given poses turned by {np.degrees(off):+.2f} degrees")
    return shared.Course(times, Rotation.from_euler("z", off) * given, times, places, inertial)


def prepare(recording: Path, poses: Path, calibration: Path, out: Path) -> None:
    """Reads one recording and writes the drive."""
    known = DRIVES[out.stem]
    sensors, text = read_sensors(calibration), (calibration / "hik_right.yaml").read_text()
    full_lens, distortion = numbers(text, "K").reshape(3, 3), numbers(text, "distortion_coeffs")
    lens, rows, first = shared.cut_out(full_lens, tuple(numbers(text, "resolution").astype(int)))

    images, scans, inertial, wheels = read_recording(recording)
    print(f"{len(images)} images, {len(scans)} scans, {len(inertial)} inertial readings, {len(wheels)} of the wheels")
    inertial = shared.in_vehicle_axes(inertial, sensors["inertial"][:3, :3])
    start = max(inertial[0, 0], wheels[0, 0], scans[0][0]) + 0.1
    end = min(inertial[-1, 0], wheels[-1, 0], scans[-1][0]) - 0.1
    own, stood = shared.own_course(inertial, wheels, start, end)

    true = true_course(np.loadtxt(poses), sensors["inertial"], known.slide)
    first_scan = max(own.place_times[0], true.first) + 0.2
    last_scan = min(own.place_times[-1], true.last) - 0.3
    scans = [scan for scan in scans if first_scan < scan[0] < last_scan]
    clouds = [
        shared.outside(shared.straightened(points, seconds, time, sensors["lidar"], true), VEHICLE)
        for time, points, seconds in scans
    ]
    times = np.array([scan[0] for scan in scans])
    vehicles = shared.pose(true.attitudes(times), true.path(times))
    true = shared.Course(times, Rotation.from_matrix(vehicles[:, :3, :3]), times, vehicles[:, :3, 3])
    scan_map = shared.ScanMap(times, vehicles, clouds)

    images = [image for image in images if times[0] + 1.1 < image[0] < times[-1] - 1.1]
    times = np.array([image[0] for image in images])
    vehicles = shared.pose(true.attitudes(times), true.path(times))
    beside = np.nanmedian(shared.ground_beside_wheels(scan_map, times, vehicles, BESIDE))
    print(f"sand beside the wheels {beside:+.3f} m over the axes of the wheels, used {-ORIGIN_HEIGHT:+.3f}")
    drive = shared.DriveFile(out, lens, sensors["camera"], known.mounting)
    for (time, data), vehicle in zip(images, vehicles):
        image = cv2.undistort(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), full_lens, distortion)
        image = cv2.resize(image, (shared.WIDTH, rows), interpolation=cv2.INTER_AREA)[first : first + shared.HEIGHT]
        depth = shared.scans_in_image(scan_map, time, vehicle @ sensors["camera"], lens, nearest=0.7)
        drive.add(shared.jpeg(image), depth)
    drive.save(
        times,
        true=(vehicles[:, :3, :3], vehicles[:, :3, 3]),
        own=shared.beside_true(own, times, vehicles[0, :3, :3]),
        top=ORIGIN_HEIGHT,
        track=HALF_TRACK,
        speed=np.interp(times, wheels[:, 0], wheels[:, 1]),
        still=stood,
    )


def main() -> None:
    """Makes the drive."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path, help="the .bag file")
    parser.add_argument("poses", type=Path, help="GT_pose.txt of this recording")
    parser.add_argument("--calibration", type=Path, required=True, help="folder with its two files")
    parser.add_argument("--name", required=True, choices=list(DRIVES), help="name of the drive in the paper")
    parser.add_argument("--output", type=Path, required=True, help="folder for the drives")
    args = parser.parse_args()
    prepare(args.recording, args.poses, args.calibration, args.output / f"{args.name}.npz")


if __name__ == "__main__":
    main()
