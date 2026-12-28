#!/usr/bin/env python3
"""Turns own recordings into drives.

    python scripts/prepare/rosbag.py A1/ A2/ B1/ --calibration calibration.yaml --output drives/

A recording is a ROS 1 .bag file, a ROS 2 folder, or a single .db3 or .mcap file, made as docs/field_recording says. The
calibration file is the form of the same guide. Every recording becomes a drive with

  - images of 512 x 320 pixels without distortion, one for every 0.1 m driven, so that key images 0.5 m apart are there
  - the own motion: attitude from the inertial unit, whose offset is measured while the vehicle stands at the start, and
    the way from the wheels
  - the truth: the motion from matching the scans of the lidar, and the points of all scans within one second of an
    image, drawn into it

The recording of the 20 m straight that the form names is used first. The ground around the standing vehicle and the
driven direction give the axes of the vehicle, and with them the pose of the camera. The tape measure gives the size of
the wheels. README.md in this folder says which of the printed lines to look at.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shared import (
    UP,
    Course,
    DriveFile,
    ScanMap,
    SmallImages,
    beside_true,
    in_reach,
    in_vehicle_axes,
    inertial_row,
    levelled,
    moved,
    outside,
    own_course,
    pose,
    read_cloud,
    scans_in_image,
    stamp,
    straightened,
)

from treadmap.drive import driven_distance

SPACING = 0.1  # metres driven between two images of the drive
KINDS = {
    "camera": ("sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image"),
    "imu": ("sensor_msgs/msg/Imu",),
    "wheels": (
        "nav_msgs/msg/Odometry",
        "geometry_msgs/msg/TwistStamped",
        "geometry_msgs/msg/Twist",
        "sensor_msgs/msg/JointState",
    ),
    "lidar": (
        "sensor_msgs/msg/PointCloud2",
        "livox_ros_driver/msg/CustomMsg",
        "livox_ros_driver2/msg/CustomMsg",
    ),
}
DEPTH_CAMERA = {  # words in the topics of a depth camera. Its images and points are no front camera and no lidar
    "camera": ("depth", "infra", "disparity", "confidence", "range", "nearir", "signal", "reflec"),
    "lidar": ("depth", "camera", "realsense", "kinect"),
}
LIVOX_POINT = "uint32 offset_time\nfloat32 x\nfloat32 y\nfloat32 z\nuint8 reflectivity\nuint8 tag\nuint8 line\n"
LIVOX_SCAN = "std_msgs/Header header\nuint64 timebase\nuint32 point_num\nuint8 lidar_id\nuint8[3] rsvd\n"


# ---------------------------------------------------------------------------------------------------------- calibration


@dataclass
class Calibration:
    """What the form docs/field_recording/forms/calibration.yaml says, in the axes of this file.

    The origin of the vehicle axes lies in the middle between the axles, at their height.
    """

    images: SmallImages
    camera_from_lidar: np.ndarray  # 4 x 4
    vehicle_from_unit: np.ndarray  # 3 x 3, inertial unit, by the drawing or by eye
    camera_place: np.ndarray  # in vehicle axes
    axle_height: float
    half_track: float
    half_wheelbase: float
    topics: dict[str, str]
    straight: Path | None  # recording of the 20 m straight
    straight_length: float  # by the tape measure

    @classmethod
    def read(cls, path: Path) -> Calibration:
        """Reads the filled in form."""
        form = yaml.safe_load(path.read_text())
        camera, wheels = form["camera"], form["wheels"]
        needed = {
            "camera": (camera, ("width", "height", "height_above_ground")),
            "wheels": (wheels, ("track_width", "radius_loaded")),
        }
        empty = [f"{part}.{key}" for part, (entries, keys) in needed.items() for key in keys if not entries[key]]
        empty += [] if camera["K"][0] else ["camera.K"]
        if empty:
            raise SystemExit(f"{path}: please fill in {', '.join(empty)}")
        fx, fy, cx, cy = camera["K"]
        fisheye = camera["distortion_model"] in ("equidistant", "fisheye")
        distortion = np.array(camera["D"], float)[: 4 if fisheye else None]
        lens = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        lidar, straight = form["camera_from_lidar"], form["straight_20m"]
        axle, half_wheelbase = wheels["radius_loaded"], wheels["wheelbase"] / 2
        place = camera["ahead_of_front_axle"] + half_wheelbase, camera["left_of_centre_line"]
        return cls(
            images=SmallImages(lens, distortion, (camera["width"], camera["height"]), fisheye),
            camera_from_lidar=pose(np.array(lidar["R"], float), np.array(lidar["t"], float)),
            vehicle_from_unit=np.array(form["body_from_imu"]["R"], float),
            camera_place=np.array([*place, camera["height_above_ground"] - axle]),
            axle_height=axle,
            half_track=wheels["track_width"] / 2,
            half_wheelbase=half_wheelbase,
            topics={kind: topic for kind, topic in form["topics"].items() if topic},
            straight=path.parent / straight["recording"] if straight["recording"] else None,
            straight_length=straight["tape_measure"],
        )


@dataclass
class Recording:
    """Messages of a recording with the time stamps of the sensors, in the axes of the sensors."""

    images: list[tuple[float, np.ndarray]]  # finished images, coded
    inertial: np.ndarray  # rows of time, turn rate and acceleration
    wheels: np.ndarray  # rows of time, speed and yaw rate
    scans: list[tuple[float, np.ndarray, np.ndarray]]  # time, points, seconds since the time

    @property
    def departure(self) -> float:
        """Time at which the vehicle starts to drive, by the wheels, or to turn on the spot, by the gyroscope."""
        times, turn_rate = self.inertial[:, 0], self.inertial[:, 1:4]
        half = max(1, int((times < times[0] + 0.5).sum()))
        total = np.cumsum(np.r_[np.zeros((1, 3)), turn_rate], 0)
        mean = (total[half:] - total[:-half]) / half  # over the half second before each reading
        turns = np.abs(mean - turn_rate[: 2 * half].mean(0)).max(1) > 0.01
        moving = np.r_[times[half - 1 :][turns], self.wheels[np.abs(self.wheels[:, 1]) > 0.02, 0]]
        return float(moving.min()) if len(moving) else float(times[-1])


# ------------------------------------------------------------------------------------------------------------- messages


def colours(message) -> np.ndarray:
    """Image (blue, green and red, or grey) out of an image message."""
    data = np.frombuffer(message.data, np.uint8)
    if hasattr(message, "format"):
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    name = message.encoding.lower()
    rows = data.reshape(message.height, message.step)
    if name in ("mono8", "8uc1"):
        return rows[:, : message.width]
    if name in ("mono16", "16uc1"):
        wide = rows[:, : 2 * message.width].copy().view(">u2" if message.is_bigendian else "<u2")
        return (wide >> 8).astype(np.uint8)
    if name.startswith("bayer") and name.endswith("8"):
        pattern = name.split("_")[1][:4].upper()  # for example RGGB
        return cv2.cvtColor(rows[:, : message.width], getattr(cv2, f"COLOR_Bayer{pattern}2BGR"))
    if name in ("yuv422", "uyvy", "yuv422_yuy2", "yuyv"):
        code = cv2.COLOR_YUV2BGR_UYVY if name in ("yuv422", "uyvy") else cv2.COLOR_YUV2BGR_YUY2
        return cv2.cvtColor(rows[:, : 2 * message.width].reshape(message.height, message.width, 2), code)
    codes = {"bgr8": None, "rgb8": cv2.COLOR_RGB2BGR, "bgra8": cv2.COLOR_BGRA2BGR, "rgba8": cv2.COLOR_RGBA2BGR}
    if name not in codes:
        raise SystemExit(f"images of the kind {message.encoding} are not known here, record bgr8 or JPEG")
    channels = 4 if name.endswith("a8") else 3
    image = rows[:, : channels * message.width].reshape(message.height, message.width, channels)
    return image if codes[name] is None else cv2.cvtColor(image, codes[name])


def wheel_row(message, time: float, calibration: Calibration) -> tuple[float, float, float]:
    """Time, speed (m/s) and yaw rate (rad/s, nan if unknown) out of a message about the wheels."""
    if hasattr(message, "velocity"):  # turn rate of every wheel, rad/s
        rates = np.asarray(message.velocity, float) * calibration.axle_height
        sides = [rates[[side in name.lower() for name in message.name]] for side in ("left", "right")]
        if all(len(side) for side in sides):
            left, right = (side.mean() for side in sides)
            return time, (left + right) / 2, (right - left) / (2 * calibration.half_track)
        return time, float(rates.mean()), np.nan
    twist = getattr(message, "twist", message)
    twist = getattr(twist, "twist", twist)
    return time, twist.linear.x, twist.angular.z


def read_livox(message) -> tuple[np.ndarray, np.ndarray]:
    """The same as read_cloud() for a message of the Livox driver."""
    rows = np.array([(point.x, point.y, point.z, point.offset_time) for point in message.points])
    return rows[:, :3].astype(np.float32), (rows[:, 3] * 1e-9).astype(np.float32)


def choose_topics(connections: list, wanted: dict[str, str]) -> dict[str, str]:
    """Kind of sensor for every topic that is read. wanted: topics from the calibration form, the others are guessed."""
    chosen = {}
    for kind, types in KINDS.items():
        found = [c for c in connections if c.msgtype in types and c.topic == wanted.get(kind, c.topic)]
        if found:
            words = DEPTH_CAMERA.get(kind, ())
            best = min(
                found, key=lambda c: (any(w in c.topic.lower() for w in words), types.index(c.msgtype), -c.msgcount)
            )
            chosen[best.topic] = kind
            print(f"  {kind:<7}{best.topic}")
        elif kind == "lidar":
            print("  no lidar, the drive gets no truth")
        else:
            raise SystemExit(f"no messages for {kind}: {wanted.get(kind) or ' or '.join(types)}")
    return chosen


def read_recording(path: Path, calibration: Calibration) -> Recording:
    """Reads a ROS 1 or ROS 2 recording. The images are finished at once, up to 25 per second."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    types = get_typestore(Stores.ROS2_HUMBLE)
    for package in ("livox_ros_driver", "livox_ros_driver2"):
        types.register(get_types_from_msg(LIVOX_POINT, f"{package}/msg/CustomPoint"))
        types.register(get_types_from_msg(LIVOX_SCAN + f"{package}/CustomPoint[] points\n", f"{package}/msg/CustomMsg"))
    if path.suffix in (".db3", ".mcap") and (path.parent / "metadata.yaml").exists():
        path = path.parent
    images, scans, inertial, wheels = [], [], [], []
    with AnyReader([path], default_typestore=types) as bag:
        kinds = choose_topics(bag.connections, calibration.topics)
        for connection, arrival, raw in bag.messages([c for c in bag.connections if c.topic in kinds]):
            message, kind = bag.deserialize(raw, connection.msgtype), kinds[connection.topic]
            time = stamp(message) if hasattr(message, "header") else 0.0
            time = time or arrival * 1e-9
            if kind == "camera":
                if not images or time - images[-1][0] > 0.04:
                    images.append((time, calibration.images(colours(message))))
            elif kind == "imu":
                inertial.append((time, *inertial_row(message)[1:]))
            elif kind == "wheels":
                wheels.append(wheel_row(message, time, calibration))
            else:
                points, seconds = read_livox(message) if hasattr(message, "points") else read_cloud(message)
                scans.append((time, *in_reach(points, seconds, 0.5, 70)))
    inertial, wheels = (np.array(sorted(rows)) for rows in (inertial, wheels))
    rising = [rows[np.r_[True, np.diff(rows[:, 0]) > 0]] for rows in (inertial, wheels)]
    return Recording(sorted(images, key=lambda x: x[0]), *rising, sorted(scans, key=lambda x: x[0]))


# ---------------------------------------------------------------------------------------------------------- true motion


def thinned(points: np.ndarray, cell: float) -> np.ndarray:
    """One point (n x 3) for every cell of a grid."""
    index = np.floor(points / cell).astype(np.int64)
    index -= index.min(0)
    size = index.max(0) + 1
    _, first = np.unique((index[:, 0] * size[1] + index[:, 1]) * size[2] + index[:, 2], return_index=True)
    return points[first]


def plane_normals(points: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normals (n x 3) of the planes through the points `near` around each point, and whether there is such a plane."""
    distance, partner = cKDTree(near).query(points, k=14, distance_upper_bound=0.7)
    found = np.isfinite(distance)
    count = found.sum(1)
    around = near[np.where(found, partner, 0)] * found[..., None]
    around = (around - around.sum(1, keepdims=True) / count[:, None, None]) * found[..., None]
    spread, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", around, around))
    flat = (count >= 6) & (spread[:, 1] > 0.1 * spread[:, 2]) & (spread[:, 0] < 0.1 * spread[:, 1])
    return axes[:, :, 0], flat


class PlaneMatcher:
    """True motion from matching every scan with the last ones, points against planes.

    Fields and beaches are flat. The rings of a lidar look the same from every place there, and matching points against
    points (ScanMatcher) stays behind. Against planes, the ground only tells the height and the tilt of the vehicle.
    How far it has come is told by what stands on the ground. The wheels have no say in this, because they slip. The
    gyroscope holds the yaw between two scans, because a lidar with few beams sees few points on upright things.
    """

    CELL = 0.25  # metres, one point is used for every cell of this size
    NEAREST, FARTHEST = 1.0, 40.0  # distance of the points from the vehicle, metres
    SCANS, SPACING = 40, 0.25  # so many earlier scans are kept, one for every 0.25 m
    LIMITS = (1.0,) * 4 + (0.5,) * 4 + (0.3,) * 7  # farthest partner of a point in every round, metres
    YAW = 0.03  # degrees, the yaw between two scans is held about this close to the one of the gyroscope

    def __init__(self) -> None:
        self.points: list[np.ndarray] = []  # kept scans on the true path
        self.normals: list[np.ndarray] = []
        self.vehicle, self.before, self.kept_at = np.eye(4), np.eye(4), np.zeros(3)

    def add(self, points: np.ndarray, guess: np.ndarray) -> np.ndarray:
        """Pose of the vehicle at the next scan. Arguments as in ScanMatcher.add()."""
        distance = np.linalg.norm(points, axis=1)
        points = points[(distance > self.NEAREST) & (distance < self.FARTHEST)].astype(np.float64)
        points = thinned(points, self.CELL)
        if self.points:
            self.vehicle = self.match(points, self.vehicle @ np.linalg.inv(self.before) @ guess)
        self.before = guess
        place = self.vehicle[:3, 3]
        if len(self.points) < 3 or np.linalg.norm(place - self.kept_at) > self.SPACING:
            self.keep(moved(points, self.vehicle))
            self.kept_at = place.copy()
        return self.vehicle.copy()

    def match(self, points: np.ndarray, guess: np.ndarray) -> np.ndarray:
        """Pose at which the points lie in the planes of the kept scans. guess: pose by the own motion."""
        known, normals = np.concatenate(self.points), np.concatenate(self.normals)
        tree, vehicle = cKDTree(known), guess
        for limit in self.LIMITS:
            here = moved(points, vehicle)
            distance, partner = tree.query(here, distance_upper_bound=limit)
            found = np.isfinite(distance)
            if found.sum() < 50:
                break
            here, normal = here[found], normals[partner[found]]
            off = ((here - known[partner[found]]) * normal).sum(1)
            usual = max(0.02, 1.5 * np.median(np.abs(off)))
            weight = 1 / (1 + (off / usual) ** 2) ** 2  # things that have moved lose their weight
            change = np.c_[np.cross(here - vehicle[:3, 3], normal), normal]  # of the distance, by turning and moving
            square = (change * weight[:, None]).T @ change + 1e-3 * np.eye(6)
            pull = change.T @ (weight * off)
            hold, axis = (usual / np.radians(self.YAW)) ** 2, vehicle[:3, 2]
            square[:3, :3] += hold * np.outer(axis, axis)
            pull[:3] += hold * axis * (axis @ Rotation.from_matrix(vehicle[:3, :3] @ guess[:3, :3].T).as_rotvec())
            step = -np.linalg.solve(square, pull)
            turn = Rotation.from_rotvec(step[:3]).as_matrix()
            vehicle = pose(turn @ vehicle[:3, :3], vehicle[:3, 3] + step[3:])
        return vehicle

    def keep(self, points: np.ndarray) -> None:
        """Takes a scan on the true path into the map, with the normals of the planes around its points."""
        normals, flat = plane_normals(points, np.concatenate([*self.points, points]))
        self.points = [*self.points, points[flat]][-self.SCANS :]
        self.normals = [*self.normals, normals[flat]][-self.SCANS :]


# -------------------------------------------------------------------------------------------------- axes of the vehicle


@dataclass
class Rig:
    """Sensors on the vehicle, and the size of its wheels."""

    camera: np.ndarray  # poses in the vehicle, 4 x 4
    lidar: np.ndarray
    unit: np.ndarray  # 3 x 3, axes of the inertial unit to vehicle axes
    wheel_scale: float  # distance of the wheels over the true distance


def rig_with_axes(calibration: Calibration, up: np.ndarray, ahead: np.ndarray) -> Rig:
    """Rig for the upward and the forward axis of the vehicle, both given in lidar axes. Only ahead may be tilted."""
    ahead = ahead - (ahead @ up) * up
    ahead = ahead / np.linalg.norm(ahead)
    turn = np.stack([ahead, np.cross(up, ahead), up])  # lidar axes to vehicle axes
    camera = pose(turn @ calibration.camera_from_lidar[:3, :3].T, calibration.camera_place)
    return Rig(camera, camera @ calibration.camera_from_lidar, calibration.vehicle_from_unit, 1.0)


def ground_plane(points: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, float]:
    """Upward normal of the ground and height of the lidar over it.

    points: lidar axes (n x 3), while the vehicle stands. up: first guess, up to 35 degrees off.
    """
    distance = np.linalg.norm(points, axis=1)
    points = points[(distance > 1) & (distance < 10) & (points @ up < -0.1)]
    random = np.random.default_rng(0)
    points = points[random.permutation(len(points))[:20000]]
    best, normal, height = 0, up, 0.0
    for corners in points[random.integers(0, len(points), (500, 3))]:
        trial = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        length = np.linalg.norm(trial)
        if length < 1e-6 or abs(trial @ up) < np.cos(np.radians(35)) * length:
            continue
        trial = trial / length * np.sign(trial @ up)
        hits = int((np.abs((points - corners[0]) @ trial) < 0.03).sum())
        if hits > best:
            best, normal, height = hits, trial, -float(corners[0] @ trial)
    for _ in range(5):
        near = points[np.abs(points @ normal + height) < 0.03]
        middle = near.mean(0)
        smallest = np.linalg.svd(near - middle, full_matrices=False)[2][2]
        normal = smallest * np.sign(smallest @ up)
        height = -float(middle @ normal)
    return normal, height


def check_way(times: np.ndarray, by_wheels: np.ndarray, by_lidar: np.ndarray) -> None:
    """Warns if the true way is longer than the one of the wheels, or much shorter.

    Wheels slip, but they never turn too little. And if the lidar sees nothing that stands on the ground, the true way
    stays behind. times: of the scans. by_wheels, by_lidar: poses of the vehicle (n x 4 x 4).
    """
    second = max(1, int(1 / np.median(np.diff(times))))
    wheels, lidar = (np.linalg.norm(p[second:, :3, 3] - p[:-second, :3, 3], axis=1) for p in (by_wheels, by_lidar))
    moving = wheels > 0.3
    share = np.median(lidar[moving] / wheels[moving]) if moving.any() else 1.0
    if not 0.75 < share < 1.02:
        print(f"  CHECK: the lidar sees {share:.2f} times the way of the wheels. More than 1 cannot be, and much less")
        print("  only if the wheels slip a lot. Is there enough around the vehicle that stands on the ground? If not,")
        print("  the true motion is wrong")


def follow(recording: Recording, rig: Rig, calibration: Calibration) -> tuple[Course, Course | None, ScanMap | None]:
    """Own course, true course and scans of a recording. The last two are None without a lidar.

    The own course has the right size of the wheels.
    """
    inertial = in_vehicle_axes(recording.inertial, rig.unit)
    wheels = recording.wheels / [1, rig.wheel_scale, 1]
    clocks = [inertial[:, 0], wheels[:, 0]]
    clocks += [np.array([scan[0] for scan in recording.scans])] if recording.scans else []
    start, end = max(clock[0] for clock in clocks) + 0.1, min(clock[-1] for clock in clocks) - 0.1
    stand = float(np.clip(recording.departure - inertial[0, 0] - 0.5, 1.5, 30))
    own, stood = own_course(inertial, wheels, start, end, stand=stand)
    if not stood:
        print("  CHECK: the vehicle does not stand still at the start, the offset of the gyroscope is less certain")
    if not recording.scans:
        return own, None, None

    front, side = calibration.half_wheelbase, calibration.half_track + 0.25
    box = ((-front - 0.7, front + 0.4), (-side, side), (-np.inf, 2.0))  # the vehicle itself and what stands on it
    scans = [scan for scan in recording.scans if start + 0.2 < scan[0] < end - 0.3]
    clouds = [outside(straightened(points, seconds, time, rig.lidar, own), box) for time, points, seconds in scans]
    times = np.array([scan[0] for scan in scans])
    guess, matcher = pose(own.attitudes(times), own.path(times)), PlaneMatcher()
    vehicles = np.array([matcher.add(cloud, vehicle) for cloud, vehicle in zip(clouds, guess)])
    vehicles = levelled(vehicles, guess[:, 2, :3])
    true = Course(times, Rotation.from_matrix(vehicles[:, :3, :3]), times, vehicles[:, :3, 3])
    check_way(times, guess, vehicles)
    return own, true, ScanMap(times, vehicles, clouds)


def solve_rig(recording: Recording, calibration: Calibration, straight: bool) -> Rig:
    """Axes of the vehicle and size of the wheels.

    recording: the straight on firm and level ground. Without one (straight = False), the start of a drive has to do.
    Up is the normal of the ground while the vehicle stands, ahead is where it drives.
    """
    if not recording.scans:
        raise SystemExit("the pose of the camera on the vehicle is solved with the lidar, and there is none")
    lidar_from_camera = calibration.camera_from_lidar[:3, :3].T
    standing = [points for time, points, _ in recording.scans if time < recording.departure - 0.3][-20:]
    if not standing:
        raise SystemExit("the vehicle has to stand still at the start")
    up, height = ground_plane(np.concatenate(standing), -lidar_from_camera[:, 1])
    camera = -lidar_from_camera @ calibration.camera_from_lidar[:3, 3]  # place of the camera in lidar axes
    by_tape = calibration.camera_place[2] + calibration.axle_height
    print(f"  camera {height + camera @ up:.3f} m over the ground by the lidar, {by_tape:.3f} m by the tape measure")

    rig = rig_with_axes(calibration, up, ahead=lidar_from_camera[:, 2])
    if straight:
        speed, times = np.abs(recording.wheels[:, 1]), recording.wheels[:, 0]
        driven = float(np.sum((speed[1:] + speed[:-1]) / 2 * np.diff(times)))
        rig.wheel_scale = driven / calibration.straight_length
        push = recording.inertial[recording.inertial[:, 0] < recording.departure - 0.3, 4:7].mean(0)
        lean = Rotation.align_vectors([UP], [rig.unit @ push / np.linalg.norm(push)])[0]
        rig.unit = lean.as_matrix() @ rig.unit
        print(f"  inertial unit turned by {np.degrees(lean.magnitude()):.2f} degrees, so that it stands level")
    _, true, _ = follow(recording, rig, calibration)
    if straight:
        by_lidar = np.linalg.norm(true.places[-1] - true.places[0])
        print(f"  way: {driven:.2f} m by the wheels, {by_lidar:.2f} m by the lidar, ", end="")
        print(f"{calibration.straight_length:.2f} m by the tape measure")
    span = 5.0 if straight else 1.0  # seconds
    times = np.arange(true.place_times[0], true.place_times[-1] - span, 0.2)
    steps = np.einsum("nji,nj->ni", true.attitudes(times + span / 2), true.path(times + span) - true.path(times))
    steps = steps[np.linalg.norm(steps, axis=1) > 0.3 * span]
    left, climb = (np.median(np.arctan2(steps[:, k], steps[:, 0])) for k in (1, 2))
    left_climb = np.degrees([left, climb])
    print("  the vehicle drives {:+.2f} degrees left of the view and {:+.2f} above the ground".format(*left_climb))
    solved = rig_with_axes(calibration, up, ahead=rig.lidar[:3, :3].T @ np.array([np.cos(left), np.sin(left), 0]))
    solved.unit, solved.wheel_scale = rig.unit, rig.wheel_scale
    return solved


# ------------------------------------------------------------------------------------------------------------ the drive


def prepare(recording: Recording, rig: Rig, calibration: Calibration, out: Path) -> None:
    """Writes the drive of one recording."""
    own, true, scans = follow(recording, rig, calibration)
    first, last = own.place_times[[0, -1]]
    if scans:
        first, last = scans.times[0] + 1.1, scans.times[-1] - 1.1
    images = [image for image in recording.images if first < image[0] < last]
    times = np.array([time for time, _ in images])
    driven = np.interp(times, own.place_times, driven_distance(own.places))
    new = np.diff(np.floor(driven / SPACING), prepend=-1) > 0  # the first image after every 0.1 m
    images, times = [image for image, use in zip(images, new) if use], times[new]

    drive = DriveFile(out, calibration.images.lens, rig.camera)
    if true:
        vehicles = pose(true.attitudes(times), true.path(times))
        attitude, path = beside_true(own, times, vehicles[0, :3, :3])
        for (time, image), vehicle in zip(images, vehicles):
            drive.add(image, scans_in_image(scans, time, vehicle @ rig.camera, drive.lens, nearest=0.7))
    else:
        attitude, path = own.attitudes(times), own.path(times) - own.path(times[:1])
        for _, image in images:
            drive.add(image)
    drive.save(
        times,
        own=(attitude, path * rig.wheel_scale),  # as the wheels count
        true=(vehicles[:, :3, :3], vehicles[:, :3, 3]) if true else None,
        top=calibration.axle_height,
        track=calibration.half_track,
        mounting_angle=0.0,
        wheel_scale=rig.wheel_scale,
        speed=np.interp(times, recording.wheels[:, 0], recording.wheels[:, 1]),
    )


def main() -> None:
    """Makes one drive of every recording."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", type=Path, nargs="+", help="recordings of drives")
    parser.add_argument("--calibration", type=Path, required=True, help="the filled in form calibration.yaml")
    parser.add_argument("--output", type=Path, required=True, help="folder for the drives")
    args = parser.parse_args()
    calibration, rig = Calibration.read(args.calibration), None
    if calibration.straight:
        print(f"{calibration.straight.name}, the straight:")
        rig = solve_rig(read_recording(calibration.straight, calibration), calibration, straight=True)
    for path in args.recordings:
        name = path.name if path.is_dir() else path.stem
        print(f"{name}:")
        recording = read_recording(path, calibration)
        if not calibration.straight:
            print("  CHECK: the form names no straight. The size of the wheels stays as it is, and the axes of the")
            print("  vehicle come from this drive, which is only right if it starts on firm ground")
            rig = solve_rig(recording, calibration, straight=False)
        prepare(recording, rig, calibration, args.output / f"{name}.npz")


if __name__ == "__main__":
    main()
