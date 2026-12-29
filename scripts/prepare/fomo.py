#!/usr/bin/env python3
"""Turns recordings of FoMo into drives.

    python scripts/prepare/fomo.py data/2025-08-20/blue_2025-08-20-11-25 --output drives/

The vehicle is a Warthog, on tracks from January to March 2025 and on wheels in the other months. README.md says how to
get a recording from the open archive. Its folder is used as it is published:
  zedx_left/*.png                 images of the left eye of the stereo camera, named by their time in microseconds
  leishen/*.bin                   scans of the front lidar
  vectornav.csv, odom.csv         inertial unit, and speed and yaw rate of the wheels or tracks
  gt.txt                          positions of the satellites
  calib/transforms.json, calib/zedx_left.json

Every second image is used, five per second. The true motion comes from matching one scan per image (KISS-ICP), with the
own motion as the first guess. The satellites only serve to find places where this went wrong. Their clock is off by up
to 0.8 s on single days, so it is first set by the speed of the vehicle.

Drives of the paper: all recordings of the blue route are for the test. green_2025-08-20-11-39, yellow_2025-03-10-17-22,
magenta_2025-01-30-15-03 and yellow_2025-11-03-19-28 are for the validation, all others for the training.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shared
from scipy.spatial.transform import Rotation

SCAN = np.dtype([(name, "<f4") for name in ("x", "y", "z", "intensity")] + [("ring", "<u2"), ("time", "<u8")])
HALF_TRACK = 0.55
HEIGHT_TRACKS, HEIGHT_WHEELS = 1.190, 1.097  # from the ground up to base_link, measured with both eyes of the camera
IMAGES_AT_ONCE = 60  # so many images and scans are read ahead

# Pose of the lidar against the left camera. The first correction makes its points agree with the depth from the two
# eyes of the stereo camera, on the red and the orange route. The second one was solved from pairs of images of the
# training routes, as for the other data sets.
LIDAR_TURN = np.array([0.00193031, 0.00407421, -0.00193687])  # small turn about the axes of the vehicle, radians
LIDAR_SHIFT = np.array([0.0478037, 0.00848243, -0.0746906])  # metres, vehicle axes
LIDAR_DELAY = 0.0327426  # seconds
MOUNTING = shared.Mounting(lift=-0.00451798, tilt=0.0368610, up=0.351915, left=0.328367)


def read_sensors(folder: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Poses of the lidar, the camera and the inertial unit in the vehicle (base_link), and the lens for 512 pixels."""
    links = {}
    for link in json.loads((folder / "calib" / "transforms.json").read_text()):
        turn = Rotation.from_quat([link["orientation"][k] for k in "xyzw"]).as_matrix()
        links[link["from"], link["to"]] = shared.pose(turn, np.array([link["position"][k] for k in "xyz"]))
    base = links["base_link", "robosense"]
    camera = base @ links["robosense", "zedx_left"]
    sensors = dict(
        lidar=base @ links["robosense", "leishen"], camera=camera, inertial=camera @ links["zedx_left", "vectornav"]
    )
    lens = np.array(json.loads((folder / "calib" / "zedx_left.json").read_text())["k"]).reshape(3, 3)
    lens[:2] *= shared.WIDTH / 1920
    return sensors, lens


def read_table(path: Path) -> np.ndarray:
    """Rows of a .csv file with the time in seconds in the first column, without gaps and jumps back in time."""
    rows = np.genfromtxt(path, delimiter=",", skip_header=1)
    rows = rows[np.isfinite(rows).all(1)]
    rows = rows[rows[:, 0] > np.r_[-np.inf, np.maximum.accumulate(rows[:-1, 0])]]
    rows[:, 0] /= 1e6
    return rows


def named_by_time(folder: Path, step: int = 1) -> tuple[list[Path], np.ndarray]:
    """Files of a folder, and the times in their names in seconds."""
    files = sorted(folder.iterdir())[::step]
    return files, np.array([int(file.stem) for file in files]) / 1e6


def read_scan(path: Path, time: float, lidar: np.ndarray, speed: float, yaw_rate: float) -> np.ndarray:
    """Points of a scan as the vehicle sees them at a time, in vehicle axes.

    The motion since each point was measured is taken out, with the speed (m/s) and the yaw rate (rad/s) of the moment.
    """
    scan = np.fromfile(path, SCAN)
    points = np.stack([scan[axis] for axis in "xyz"], 1).astype(np.float64)
    points, seconds = shared.in_reach(points, scan["time"] / 1e6 - time, 1.6, 80)
    x, y, z = shared.moved(points, lidar).T
    seen = ~((x < 1.95) & (np.abs(y) < 1.05))  # not the vehicle itself
    x, y, z, seconds = x[seen], y[seen], z[seen], seconds[seen]
    cos, sin = np.cos(yaw_rate * seconds), np.sin(yaw_rate * seconds)
    return np.stack([cos * x - sin * y + speed * seconds, sin * x + cos * y, z], 1)


def corrected_depth(depth: np.ndarray, lens: np.ndarray, camera: np.ndarray, speed: float) -> np.ndarray:
    """Depth map after the correction of the pose and the clock of the lidar. camera: its pose in the vehicle."""
    points = shared.moved(shared.points_of(depth.astype(np.float16), lens), camera)
    points = points + np.cross(LIDAR_TURN, points) + LIDAR_SHIFT
    points[:, 0] += speed * LIDAR_DELAY
    points = (points - camera[:3, 3]) @ camera[:3, :3]
    return shared.lidar_image(points, lens, nearest=0.8, window=5, deeper=1.15)


def prepare(folder: Path, out: Path) -> None:
    """Reads one recording and writes the drive."""
    sensors, lens = read_sensors(folder)
    camera, axes = sensors["camera"], sensors["inertial"][:3, :3]
    satellites = np.loadtxt(folder / "gt.txt")
    odometry, vectornav = read_table(folder / "odom.csv"), read_table(folder / "vectornav.csv")
    wheels = odometry[:, [0, 8, 13]]  # time, speed, yaw rate
    inertial = np.c_[vectornav[:, 0], vectornav[:, 1:4] @ axes.T, vectornav[:, 4:7] @ axes.T]
    files, times = named_by_time(folder / "zedx_left", step=2)
    first = max(satellites[0, 0], wheels[0, 0], inertial[0, 0]) + 0.5
    last = min(satellites[-1, 0], wheels[-1, 0], inertial[-1, 0]) - 0.5
    used = (times > first) & (times < last)
    files, times = [file for file, use in zip(files, used) if use], times[used]
    scans, scan_times = named_by_time(folder / "leishen")
    scan_times = scan_times + 0.05  # the middle of the scan

    own, stood = shared.own_course(inertial, wheels, times[0], times[-1] + shared.GRID)
    guess = shared.pose(own.attitudes(times), own.path(times))
    speed = np.interp(times, wheels[:, 0], wheels[:, 1])
    offset = inertial[: int((inertial[:, 0] < inertial[0, 0] + 1.5).sum()), 3].mean() if stood else 0.0
    yaw_rate = np.interp(times, inertial[:, 0], inertial[:, 3] - offset)

    def read(i: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Image and scan. No scan if the lidar has none within 0.12 s."""
        image = cv2.resize(cv2.imread(str(files[i])), (shared.WIDTH, shared.HEIGHT), interpolation=cv2.INTER_AREA)
        k = int(np.argmin(np.abs(scan_times - times[i])))
        if abs(scan_times[k] - times[i]) > 0.12:
            return shared.jpeg(image), None
        return shared.jpeg(image), read_scan(scans[k], times[i], sensors["lidar"], speed[i], yaw_rate[i])

    drive, matcher = shared.DriveFile(out, lens, camera, MOUNTING), shared.ScanMatcher(nearest=2.0)
    vehicles, missing = [], np.zeros(len(times), bool)
    with ThreadPoolExecutor(16) as pool:
        for start in range(0, len(times), IMAGES_AT_ONCE):
            part = range(start, min(start + IMAGES_AT_ONCE, len(times)))
            for i, (image, points) in zip(part, pool.map(read, part)):
                missing[i] = points is None
                if missing[i]:
                    vehicles.append(vehicles[-1] if vehicles else np.eye(4))
                    drive.add(image, np.zeros((shared.HEIGHT, shared.WIDTH), np.float32))
                    continue
                vehicles.append(matcher.add(points[::2], guess[i]))
                points = (points - camera[:3, 3]) @ camera[:3, :3]
                depth = shared.lidar_image(points, lens, nearest=1.0, window=5, deeper=1.15)
                drive.add(image, corrected_depth(depth, lens, camera, speed[i]))
    vehicles = shared.levelled(np.array(vehicles), shared.at_times(times, inertial[:, 0], inertial[:, 4:7]))
    delay = shared.clock_delay(times, vehicles[:, :3, 3], satellites[:, 0], satellites[:, 1:4])
    tracks = re.search(r"_2025-0[123]-", folder.name)
    drive.save(
        times,
        true=(vehicles[:, :3, :3], vehicles[:, :3, 3]),
        own=shared.beside_true(own, times, vehicles[0, :3, :3]),
        top=HEIGHT_TRACKS if tracks else HEIGHT_WHEELS,
        track=HALF_TRACK,
        speed=speed,
        still=stood,
        bad=missing,
        pn=shared.at_times(times + delay, satellites[:, 0], satellites[:, 1:4]),
    )


def main() -> None:
    """Makes one drive of every recording."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", type=Path, nargs="+", help="folders of the recordings")
    parser.add_argument("--output", type=Path, required=True, help="folder for the drives")
    args = parser.parse_args()
    for folder in args.recordings:
        prepare(folder, args.output / f"{folder.name}.npz")


if __name__ == "__main__":
    main()
