#!/usr/bin/env python3
"""Turns pieces of the recordings of the Great Outdoors data set (GO) into drives.

    python scripts/prepare/go.py bags/ --devkit go-devkit/ --drives go_a go_b --output drives/

The vehicle is a Warthog on wheels with a Basler camera and an Ouster lidar with 64 beams. `bags/` holds the .bag files
of the data set. The table DRIVES below says which piece of which recording a drive is. The devkit of the data set holds
the poses of the sensors.

The true motion comes from matching the scans of the lidar (KISS-ICP), with the own motion as the first guess. The
offset of the gyroscope is taken from the last time that the vehicle stood before the piece begins.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import shared
import yaml
from scipy.spatial.transform import Rotation

CAMERA, LENS = "/lester/stereo_left/image_rect_color/compressed", "/lester/stereo_left/camera_info"
LIDAR, INERTIAL, WHEELS = "/lester/lidar_points", "/lester/imu/data", "/lester/warthog_velocity_controller/odom"
HALF_TRACK = 0.55
VEHICLE = ((-1.3, 1.25), (-1.0, 1.0), (-np.inf, 1.6))  # box around the vehicle itself, vehicle axes
BESIDE = (1.6, 0.95, 1.5, -0.8, 0.4)  # where the ground beside the wheels is looked for


@dataclass(frozen=True)
class Season:
    """What the drives of one year have in common. Both were solved on a drive over a gravel lot in the same week."""

    origin_height: float  # of the vehicle axes (base_link) over the ground, metres
    mounting: shared.Mounting


WINTER = Season(-0.036, shared.Mounting(lift=0.00438194, tilt=0.410189, up=0.440241, left=-0.158680))
SPRING = Season(-0.072, shared.Mounting(lift=0.0251353, tilt=0.251679, up=-0.132907, left=0.170408))


@dataclass(frozen=True)
class Piece:
    """Piece of a recording between two moments of arrival (seconds since 1970)."""

    season: Season
    recording: str
    first: float = 0.0
    last: float = np.inf


DRIVES = {
    "go_a": Piece(WINTER, "2025-01-24-09-44-24_newcal", 1737730017.184, 1737730347.167),
    "go_b": Piece(WINTER, "2025-01-24-12-01-38_newcal", 1737738280.994, 1737738610.998),
    "go_c": Piece(WINTER, "2025-01-24-10-02-23_newcal", 1737731195.397, 1737731525.390),
    "go_d": Piece(WINTER, "2025-01-24-10-42-36_newcal", 1737733508.848, 1737733838.843),
    "go_e": Piece(WINTER, "2025-01-24-10-24-27", 1737732470.178, 1737732800.165),
    "go_f": Piece(WINTER, "2025-01-23-16-57-14", 1737669687.656, 1737670017.663),
    "go_g": Piece(WINTER, "2025-01-23-17-19-16", 1737671109.160, 1737671439.152),
    "go_h": Piece(WINTER, "2025-01-23-11-44-47", 1737651191.086, 1737651521.079),
    "go_s_a": Piece(SPRING, "tamu_full_stack_morning_run_1_2024-04-24-08-30-42", 1713961994.602, 1713962324.588),
    "go_s_b": Piece(SPRING, "tamu_full_stack_morning_run_2_2024-04-24-08-46-21", 1713963133.634, 1713963463.587),
    "go_s_c": Piece(SPRING, "tamu_full_stack_ravine_run_1_2024-04-23-12-21-36", 1713889998.729, 1713890328.728),
    "go_s_d": Piece(SPRING, "tamu_full_stack_route_1_run_2_2024-04-23-10-27-20", 1713883142.612, 1713883472.613),
    "go_s_e": Piece(SPRING, "route1_morning_2024-04-23-08-24-52", 1713875594.784, 1713875924.786),
    # the gravel lots of both years, not in the test
    "go_lot": Piece(WINTER, "2025-01-24-13-07-50_newcal"),
    "go_s_lot": Piece(SPRING, "tamu_full_high_speed_run_1_2024-04-23-15-46-20", last=1713901789.038),
}


def read_sensors(devkit: Path, recording: str) -> dict[str, np.ndarray]:
    """Poses of the lidar, the camera and the inertial unit in the vehicle (base_link), 4 x 4.

    All recordings of 2025 get the calibration of 24 January. With the ones that belong to the other recordings, the
    lidar ground lies up to 7 % off in the images.
    """
    winter = "2025-" in recording
    file = devkit / "src" / "go_devkit" / "registry" / f"calib_{2025 if winter else 2024}.yaml"
    calibration = yaml.safe_load(file.read_text())
    profiles = calibration.get("tf_profiles", {})
    own = [profile for profile in profiles.values() if f"{recording}.bag" in profile.get("source_bags", [])]
    profile = profiles["jan24_newcal"] if winter else own[0] if own else {}
    links = [*calibration.get("tf_static_from_bags", []), *profile.get("tf_static_from_bags", [])]

    def link(parent: str, child: str) -> np.ndarray:
        found = next(e for e in links if (e["parent"].split("/")[-1], e["child"].split("/")[-1]) == (parent, child))
        rotation = Rotation.from_quat(found["quaternion_xyzw"]).as_matrix()
        return shared.pose(rotation, np.array(found["translation_xyz_m"]))

    plate = link("base_link", "sensor_plate_link")
    camera = plate @ link("sensor_plate_link", "stereo_left_link")
    camera[:3, :3] = camera[:3, :3] @ shared.CAMERA_AXES
    lidar, inertial = (plate @ link("sensor_plate_link", f"{name}_link") for name in ("ouster_center", "imu"))
    return dict(lidar=lidar, camera=camera, inertial=inertial)


def last_stand(bag: shared.Bag, before: float) -> np.ndarray | None:
    """Offset of the gyroscope (rad/s, axes of the unit) from the last stand of 4 s or more before a moment."""
    wheels = np.array([shared.odometry_row(message) for _, message in bag.messages((WHEELS,), stop=before)])
    if not len(wheels):
        return None
    times, speed = wheels[:, 0], np.abs(wheels[:, 1:]).max(1)
    change = np.flatnonzero(np.diff(np.r_[False, speed < 0.005, False].astype(int)))
    for begin, end in zip(change[::2][::-1], change[1::2][::-1]):
        first, last = times[begin], times[end - 1]
        if last - first < 4:
            continue
        messages = bag.messages((INERTIAL,), max(first + 0.7, last - 7), last - 0.3)
        rates = np.array([shared.inertial_row(message)[1:4] for _, message in messages])
        if len(rates) and rates.std(0).max() < 0.02:
            return rates.mean(0)
    return None


def read_piece(bag: shared.Bag, piece: Piece) -> dict:
    """Images (time, coded bytes, one every 0.2 s), scans (time, points, seconds), inertial unit, wheels and lens."""
    images, scans, inertial, wheels, lens = [], [], [], [], None
    for topic, message in bag.messages((CAMERA, LENS, LIDAR, INERTIAL, WHEELS), piece.first, piece.last):
        time = shared.stamp(message)
        if topic == LENS:
            lens = lens or (np.array(message.P).reshape(3, 4)[:3, :3], (message.width, message.height))
        elif topic == CAMERA:
            if not images or time - images[-1][0] > 0.19:
                images.append((time, bytes(message.data)))
        elif topic == LIDAR:
            scans.append((time, *shared.in_reach(*shared.read_cloud(message), 1.2, 70)))
        elif topic == INERTIAL:
            inertial.append(shared.inertial_row(message))
        else:
            wheels.append(shared.odometry_row(message))

    # If the lidar was gone for more than a second, only the longest part without such a hole is used.
    times = np.array([scan[0] for scan in scans])
    borders = np.r_[0, np.flatnonzero(np.diff(times) > 1) + 1, len(times)]
    longest = np.argmax([times[end - 1] - times[begin] for begin, end in zip(borders[:-1], borders[1:])])
    first, last = times[borders[longest]] - 0.5, times[borders[longest + 1] - 1] + 0.5
    images, scans, inertial, wheels = (
        [row for row in rows if first <= row[0] <= last] for rows in (images, scans, inertial, wheels)
    )
    inertial, wheels = np.array(sorted(inertial)), np.array(sorted(wheels))
    inertial = inertial[np.r_[True, np.diff(inertial[:, 0]) > 0]]
    return dict(images=images, scans=scans, inertial=inertial, wheels=wheels, lens=lens)


def prepare(bag: shared.Bag, name: str, sensors: dict[str, np.ndarray], out: Path) -> None:
    """Reads one piece of a recording and writes the drive."""
    piece = DRIVES[name]
    offset = last_stand(bag, piece.first) if piece.first else None
    data = read_piece(bag, piece)
    images, scans, wheels = data["images"], data["scans"], data["wheels"]
    print(f"{name}: {len(images)} images, {len(scans)} scans, offset of the gyroscope before the piece: {offset}")
    lens, rows, first_row = shared.cut_out(*data["lens"])

    axes = sensors["inertial"][:3, :3]
    inertial = shared.in_vehicle_axes(data["inertial"], axes)
    start = max(inertial[0, 0], wheels[0, 0], scans[0][0]) + 0.1
    end = min(inertial[-1, 0], wheels[-1, 0], scans[-1][0]) - 0.1
    own, stood = shared.own_course(inertial, wheels, start, end, None if offset is None else axes @ offset)

    scans = [scan for scan in scans if own.place_times[0] + 0.2 < scan[0] < own.place_times[-1] - 0.3]
    times = np.array([scan[0] for scan in scans])
    clouds = [
        shared.outside(shared.straightened(points, seconds, time, sensors["lidar"], own), VEHICLE)
        for time, points, seconds in scans
    ]
    guess = shared.pose(own.attitudes(times), own.path(times))
    matcher = shared.ScanMatcher(nearest=1.5)
    vehicles = np.array([matcher.add(cloud[::3], pose) for cloud, pose in zip(clouds, guess)])
    vehicles = shared.levelled(vehicles, guess[:, 2, :3])
    true = shared.Course(times, Rotation.from_matrix(vehicles[:, :3, :3]), times, vehicles[:, :3, 3])
    scan_map = shared.ScanMap(times, vehicles, clouds)

    images = [image for image in images if times[0] + 1.1 < image[0] < times[-1] - 1.1]
    times = np.array([image[0] for image in images])
    vehicles = shared.pose(true.attitudes(times), true.path(times))
    beside = np.nanmedian(shared.ground_beside_wheels(scan_map, times, vehicles, BESIDE))
    height = piece.season.origin_height
    print(f"ground beside the wheels {beside:+.3f} m over the axes of the vehicle, on the gravel lot {-height:+.3f} m")
    drive = shared.DriveFile(out, lens, sensors["camera"], piece.season.mounting)
    for (time, coded), vehicle in zip(images, vehicles):
        image = cv2.imdecode(np.frombuffer(coded, np.uint8), cv2.IMREAD_COLOR)
        image = cv2.resize(image, (shared.WIDTH, rows), interpolation=cv2.INTER_AREA)[first_row:][: shared.HEIGHT]
        depth = shared.scans_in_image(scan_map, time, vehicle @ sensors["camera"], lens, nearest=1.0)
        drive.add(shared.jpeg(image), depth)
    drive.save(
        times,
        true=(vehicles[:, :3, :3], vehicles[:, :3, 3]),
        own=shared.beside_true(own, times, vehicles[0, :3, :3]),
        top=height,
        track=HALF_TRACK,
        speed=np.interp(times, wheels[:, 0], wheels[:, 1]),
        still=stood or offset is not None,
    )


def main() -> None:
    """Makes the wanted drives."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bags", type=Path, help="folder with the .bag files")
    parser.add_argument("--devkit", type=Path, required=True, help="folder of the devkit of the data set")
    parser.add_argument("--drives", nargs="+", default=list(DRIVES), choices=list(DRIVES), metavar="NAME")
    parser.add_argument("--output", type=Path, required=True, help="folder for the drives")
    args = parser.parse_args()
    for name in args.drives:
        recording = DRIVES[name].recording
        bag = shared.Bag(args.bags / f"{recording}.bag")
        prepare(bag, name, read_sensors(args.devkit, recording), args.output / f"{name}.npz")


if __name__ == "__main__":
    main()
