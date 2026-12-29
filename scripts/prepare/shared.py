"""What the scripts in this folder share, from the messages of a recording to the finished drive file.

- course and own motion of a vehicle, from past data only
- a reader for the ROS 1 recordings of the data sets
- scans of a lidar: taking out the motion during a scan, matching, and drawing the points into the images
- small images without distortion, and the drive file (docs/DATA.md)
"""

from __future__ import annotations

import bz2
import io
import struct
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)  # so that a log file shows at once how far a script is

from treadmap.drive import HEIGHT, WIDTH, cameras_on_path, driven_distance

GRID = 0.02  # seconds between two steps of the integration of the wheels
UP = np.array([0, 0, 1.0])
CAMERA_AXES = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])  # a camera that looks along the x axis of the vehicle


# ------------------------------------------------------------------------------------------- poses and their course


def pose(rotation: np.ndarray, place: np.ndarray) -> np.ndarray:
    """4 x 4 matrix from a rotation and a place, or n of them."""
    out = np.zeros((*np.shape(place)[:-1], 4, 4))
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = rotation, place, 1
    return out


def moved(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Points (n x 3) after a 4 x 4 matrix."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def at_times(times: np.ndarray, known: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Values (n x k) that are known at some times, at other times."""
    return np.stack([np.interp(times, known, column) for column in values.T], 1)


def clock_delay(times: np.ndarray, path: np.ndarray, other_times: np.ndarray, other_path: np.ndarray) -> float:
    """Seconds by which the clock of another path is ahead, at most three.

    The delay is the one at which the speeds of both paths agree best, over one second and in steps of 0.05 s.
    """
    grid = np.arange(times[0] + 4, times[-1] - 4, 0.05)

    def speed(at: np.ndarray, known: np.ndarray, places: np.ndarray) -> np.ndarray:
        step = at_times(at + 0.5, known, places[:, :2]) - at_times(at - 0.5, known, places[:, :2])
        return np.linalg.norm(step, axis=1)

    reference = speed(grid, times, path)
    delays = np.arange(-60, 61) * 0.05
    fits = [np.corrcoef(reference, speed(grid + delay, other_times, other_path))[0, 1] for delay in delays]
    return float(delays[int(np.argmax(fits))])


class Course:
    """Attitude and place of the vehicle over time. In between the given times, both change evenly."""

    def __init__(
        self,
        times: np.ndarray,
        attitude: Rotation,
        place_times: np.ndarray,
        places: np.ndarray,
        sensor: np.ndarray | None = None,
    ) -> None:
        """sensor: 4 x 4, the given poses belong to a sensor that has this pose in the vehicle."""
        self.first, self.last, self.turn = times[0], times[-1], Slerp(times, attitude)
        self.place_times, self.places = place_times, places
        self.sensor = np.eye(4) if sensor is None else sensor

    def attitudes(self, times: np.ndarray) -> np.ndarray:
        """n x 3 x 3"""
        return self.turn(np.clip(times, self.first, self.last)).as_matrix() @ self.sensor[:3, :3].T

    def path(self, times: np.ndarray) -> np.ndarray:
        """n x 3, metres"""
        return at_times(times, self.place_times, self.places) - self.attitudes(times) @ self.sensor[:3, 3]


# ------------------------------------------------------------------------------------ own motion, from past data only


def stands(times: np.ndarray, turn_rate: np.ndarray, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Whether the vehicle has stood still for the last second, and the mean turn rate over this second.

    It stands if the wheels say zero and the gyroscope is quiet.
    """
    n, second = len(times), int(1 / np.median(np.diff(times)))
    moving = np.cumsum(np.r_[0, (np.abs(speed) > 0.01).astype(float)])
    total = np.cumsum(np.r_[np.zeros((1, 3)), turn_rate], 0)
    square = np.cumsum(np.r_[np.zeros((1, 3)), turn_rate**2], 0)
    end = np.arange(second, n) + 1
    mean = (total[end] - total[end - second]) / second
    spread = np.sqrt(np.maximum((square[end] - square[end - second]) / second - mean**2, 0)).max(1)
    still, mean_rate = np.zeros(n, bool), np.zeros((n, 3))
    still[end - 1] = (moving[end] == moving[end - second]) & (spread < 0.02)
    mean_rate[end - 1] = mean
    return still, mean_rate


def turned(attitude: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Attitude after a small turn (rotation vector in the axes of the vehicle)."""
    angle = np.sqrt(turn @ turn) + 1e-12
    x, y, z = turn / angle
    axis = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return attitude @ (np.eye(3) + np.sin(angle) * axis + (1 - np.cos(angle)) * axis @ axis)


def own_attitude(
    inertial: np.ndarray, wheels: np.ndarray, offset: np.ndarray | None = None, stand: float = 1.5
) -> tuple[np.ndarray, bool]:
    """Attitude of the vehicle from the inertial unit, levelled by gravity, from past data only.

    inertial: rows of time (s), turn rate (rad/s) and acceleration (m/s^2) in vehicle axes. wheels: rows of time, speed
    (m/s) and yaw rate (rad/s). offset: offset of the gyroscope from a stand before the recording begins. stand: the
    vehicle may stand for so many seconds at the start.

    The offset of the gyroscope is its mean while the vehicle stands at the start. Without such a stand it is `offset`,
    or it comes from the wheels until the first stop: while they say straight ahead, what the gyroscope still turns is
    its offset. Returns the attitudes (n x 3 x 3) and whether the vehicle stood at the start.
    """
    times, turn_rate, acceleration = inertial[:, 0], inertial[:, 1:4], inertial[:, 4:7]
    speed, yaw_rate = at_times(times, wheels[:, 0], wheels[:, 1:3]).T
    still, mean_rate = stands(times, turn_rate, speed)
    first = int((times < times[0] + stand).sum())
    stood = bool(turn_rate[:first].std(0).max() < 0.02)
    known = stood or offset is not None
    drift = turn_rate[:first].mean(0) if stood else np.zeros(3) if offset is None else np.array(offset, float)
    lean = np.zeros(3)  # offset in roll and pitch, as long as it is not known
    turned_too_far, straight = 0.0, 0.0

    gravity = acceleration[:first].mean(0)
    attitude = np.empty((len(times), 3, 3))
    attitude[0] = Rotation.align_vectors([UP], [gravity / np.linalg.norm(gravity)])[0].as_matrix()
    strength = np.linalg.norm(acceleration, axis=1)
    for i in range(1, len(times)):
        step = min(times[i] - times[i - 1], 0.1)
        if still[i] and not known:
            drift, known, lean = mean_rate[i].copy(), True, np.zeros(3)
        elif not known:
            if abs(yaw_rate[i]) < 0.04 and abs(speed[i]) > 0.2:
                turned_too_far += (turn_rate[i, 2] - yaw_rate[i]) * step
                straight += step
            drift[2] = turned_too_far / (straight + 1.5)
        pull = np.zeros(3)
        if abs(strength[i] - 9.81) < 1:
            up = attitude[i - 1][2]
            pull = np.cross(acceleration[i] / strength[i], up)
            pull = pull - up * (up @ pull)
        if not known:
            lean[:2] -= 0.002 * pull[:2] * step
        gain = 0.02 if times[i] - times[0] > 8 else 0.3
        rate = 0.5 * (turn_rate[i] + turn_rate[i - 1]) - drift - lean + gain * pull
        attitude[i] = turned(attitude[i - 1], rate * step)
    return attitude, stood


def along_axis(times: np.ndarray, attitude: Rotation, wheels: np.ndarray, start: float, end: float) -> Course:
    """Course of something that moves along the x axis of its attitude with the speed of the wheels.

    wheels: rows of time (s) and speed (m/s). The way begins at the time start with zero.
    """
    course = Course(times, attitude, np.zeros(1), np.zeros((1, 3)))
    grid = np.arange(start, end, GRID)
    velocity = course.attitudes(grid)[:, :, 0] * np.interp(grid, wheels[:, 0], wheels[:, 1])[:, None]
    steps = GRID / 2 * (velocity[1:] + velocity[:-1])
    course.place_times, course.places = grid, np.r_[np.zeros((1, 3)), np.cumsum(steps, axis=0)]
    return course


def own_course(
    inertial: np.ndarray,
    wheels: np.ndarray,
    start: float,
    end: float,
    offset: np.ndarray | None = None,
    stand: float = 1.5,
) -> tuple[Course, bool]:
    """Attitude from the inertial unit and way from the wheels along the x axis of the vehicle, from past data only.

    Arguments as in own_attitude() and along_axis(). Also returns whether the vehicle stood at the start.
    """
    attitude, stood = own_attitude(inertial, wheels, offset, stand)
    return along_axis(inertial[:, 0], Rotation.from_matrix(attitude), wheels, start, end), stood


def in_vehicle_axes(inertial: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rows of the inertial unit in vehicle axes. rotation: 3 x 3, axes of the unit to vehicle axes.

    The acceleration is scaled so that its usual strength is the one of gravity.
    """
    push = inertial[:, 4:7] @ rotation.T
    push = push * (9.81 / np.median(np.linalg.norm(push, axis=1)))
    return np.c_[inertial[:, :1], inertial[:, 1:4] @ rotation.T, push]


def beside_true(own: Course, times: np.ndarray, true_start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Own attitudes (n x 3 x 3) and path (n x 3) at some times, turned to the true heading at the first of them.

    true_start: true attitude at the first time. The path starts at zero.
    """
    turn = true_start @ own.attitudes(times[:1])[0].T
    turn = Rotation.from_euler("z", np.arctan2(turn[1, 0], turn[0, 0])).as_matrix()
    return turn @ own.attitudes(times), (own.path(times) - own.path(times[:1])) @ turn.T


# ------------------------------------------------------------------------------------ ROS 1 recordings of the data sets


def fields_of(header: bytes) -> dict[str, bytes]:
    """Fields in the header of a record."""
    fields, at = {}, 0
    while at < len(header):
        size = int.from_bytes(header[at : at + 4], "little")
        name, _, value = header[at + 4 : at + 4 + size].partition(b"=")
        fields[name.decode()] = value
        at += 4 + size
    return fields


def read_record(file) -> tuple[dict[str, bytes], bytes] | None:
    """Fields and data of the next record of a ROS 1 recording. None at the end, also if the file is cut off."""
    parts = []
    for _ in range(2):
        size = file.read(4)
        part = file.read(int.from_bytes(size, "little"))
        if len(size) < 4 or len(part) < int.from_bytes(size, "little"):
            return None
        parts.append(part)
    return fields_of(parts[0]), parts[1]


def seconds_of(value: bytes) -> float:
    """Time in a record, seconds since 1970."""
    second, nanosecond = struct.unpack("<II", value)
    return second + nanosecond * 1e-9


class Bag:
    """Reads a ROS 1 recording chunk by chunk.

    The library rosbags cannot open the recordings of BotanicGarden, because the fields of their index are not always in
    the same order. This class needs only the summary at the end of the file. Without it, as in a download that was cut
    off, the file is read from the beginning.
    """

    CHUNK, SUMMARY, CONNECTION = 5, 6, 7  # kinds of records, what else a chunk holds are messages

    def __init__(self, path: Path) -> None:
        from rosbags.typesys import Stores, get_typestore

        self.path, self.types = path, get_typestore(Stores.ROS1_NOETIC)
        self.connections: dict[int, tuple[str, str]] = {}  # topic and type of the messages
        self.chunks: list[tuple[int, float, float, set[int]]] = []  # place, first and last time, connections
        with open(path, "rb") as file:
            if file.read(13) != b"#ROSBAG V2.0\n":
                raise SystemExit(f"{path} is no ROS 1 recording")
            fields, _ = read_record(file)
            file.seek(int.from_bytes(fields["index_pos"], "little") or 2**62)
            while record := read_record(file):
                self.note(*record)
        self.chunks.sort(key=lambda chunk: chunk[0])

    def note(self, fields: dict[str, bytes], data: bytes) -> None:
        """Keeps what a record of the summary says about a connection or a chunk."""
        kind = fields["op"][0]
        if kind == self.CONNECTION:
            message_type = fields_of(data)["type"].decode().replace("/", "/msg/", 1)
            self.connections[int.from_bytes(fields["conn"], "little")] = fields["topic"].decode(), message_type
        elif kind == self.SUMMARY:
            inside = set(np.frombuffer(data, "<u4")[::2].tolist())
            place = int.from_bytes(fields["chunk_pos"], "little")
            self.chunks.append((place, seconds_of(fields["start_time"]), seconds_of(fields["end_time"]), inside))

    def chunk_data(self, topics: tuple[str, ...], start: float, stop: float) -> Iterator[bytes]:
        """Unpacked chunks that can hold messages of the topics between two times."""
        import lz4.frame

        unpack = {b"none": bytes, b"lz4": lz4.frame.decompress, b"bz2": bz2.decompress}
        wanted = {number for number, (topic, _) in self.connections.items() if topic in topics or not topics}
        with open(self.path, "rb") as file:
            for place, first, last, inside in self.chunks:
                if inside & wanted and last >= start and first < stop:
                    file.seek(place)
                    fields, data = read_record(file)
                    yield unpack[fields["compression"]](data)
            file.seek(13)
            while not self.chunks and (record := read_record(file)):
                if record[0]["op"][0] == self.CHUNK:
                    yield unpack[record[0]["compression"]](record[1])

    def messages(self, topics: tuple[str, ...] = (), start: float = 0.0, stop: float = np.inf) -> Iterator[tuple]:
        """Topic and message, for all messages of the topics that arrived from start to stop (seconds since 1970).

        topics: none stands for all.
        """
        for data in self.chunk_data(topics, start, stop):
            chunk = io.BytesIO(data)
            while record := read_record(chunk):
                fields, raw = record
                if fields["op"][0] == self.CONNECTION:
                    self.note(fields, raw)
                    continue
                topic, message_type = self.connections[int.from_bytes(fields["conn"], "little")]
                if (topic in topics or not topics) and start <= seconds_of(fields["time"]) < stop:
                    yield topic, self.types.deserialize_ros1(raw, message_type)


# ------------------------------------------------------------------------------------------------------------ lidar

NUMBERS = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}  # datatypes of a PointCloud2


def read_cloud(message) -> tuple[np.ndarray, np.ndarray]:
    """Points of a PointCloud2 message (n x 3, metres) and how long after its time stamp each was measured (n, s)."""
    order = ">" if message.is_bigendian else "<"
    names = [field.name for field in message.fields]
    formats = [order + NUMBERS[field.datatype] for field in message.fields]
    offsets = [field.offset for field in message.fields]
    layout = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=message.point_step))
    cloud = np.frombuffer(message.data, layout)
    points = np.stack([cloud[axis] for axis in "xyz"], 1).astype(np.float32)
    clock = next((name for name in ("t", "time", "timestamp", "offset_time") if name in names), None)
    if clock is None or not len(cloud):
        return points, np.zeros(len(cloud), np.float32)
    times = cloud[clock].astype(np.float64)
    if cloud[clock].dtype.kind in "iu" or abs(times[0]) > 1e14:
        times = times * 1e-9
    if abs(times[0]) > 1e8:  # a full time of day instead of the time since the start of the scan
        times = times - stamp(message)
    return points, times.astype(np.float32)


def stamp(message) -> float:
    """Time stamp of a message, seconds."""
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def inertial_row(message) -> tuple[float, ...]:
    """Time, turn rate (3, rad/s) and acceleration (3, m/s^2) of an Imu message, in the axes of the unit."""
    turn, push = message.angular_velocity, message.linear_acceleration
    return stamp(message), turn.x, turn.y, turn.z, push.x, push.y, push.z


def odometry_row(message) -> tuple[float, float, float]:
    """Time, speed (m/s) and yaw rate (rad/s) of an Odometry message."""
    return stamp(message), message.twist.twist.linear.x, message.twist.twist.angular.z


def in_reach(points: np.ndarray, seconds: np.ndarray, nearest: float, farthest: float) -> tuple[np.ndarray, np.ndarray]:
    """Points whose distance from the lidar is between two limits, without the ones that have no number."""
    distance = np.linalg.norm(points, axis=1)
    good = np.isfinite(distance) & (distance > nearest) & (distance < farthest)
    return points[good], seconds[good]


def straightened(points: np.ndarray, seconds: np.ndarray, time: float, lidar: np.ndarray, course: Course) -> np.ndarray:
    """Points of one scan as the vehicle would see them if it stood still at the time stamp, in vehicle axes.

    points, seconds: from read_cloud(), in lidar axes. lidar: 4 x 4, lidar axes to vehicle axes. The motion during the
    scan is taken out in steps of 10 ms.
    """
    out = np.empty_like(points)
    attitude, place = course.attitudes(np.array([time]))[0], course.path(np.array([time]))[0]
    step = (seconds * 100).astype(int)
    for number in np.unique(step):
        part = step == number
        then = np.array([time + (number + 0.5) / 100])
        world = moved(points[part], lidar) @ course.attitudes(then)[0].T + course.path(then)[0]
        out[part] = (world - place) @ attitude
    return out


def outside(points: np.ndarray, box: tuple[tuple[float, float], ...]) -> np.ndarray:
    """Points (vehicle axes) that do not lie on the vehicle itself. box: limits in x, y and z."""
    on_vehicle = np.all([(points[:, k] > low) & (points[:, k] < high) for k, (low, high) in enumerate(box)], 0)
    return points[~on_vehicle]


class ScanMatcher:
    """True motion from matching each scan of the lidar with the map of the ones before (KISS-ICP)."""

    def __init__(self, nearest: float) -> None:
        """nearest: points closer to the vehicle than this are not used, metres."""
        from kiss_icp.config import KISSConfig
        from kiss_icp.kiss_icp import KissICP

        config = KISSConfig()
        config.data.max_range, config.data.min_range, config.data.deskew = 70.0, nearest, False
        config.mapping.voxel_size = 0.4
        self.odometry = KissICP(config)
        self.before: np.ndarray | None = None

    def add(self, points: np.ndarray, guess: np.ndarray) -> np.ndarray:
        """Pose of the vehicle at the next scan, 4 x 4.

        points: n x 3, vehicle axes, without the motion during the scan. guess: pose by the own sensors, its step since
        the scan before is the first guess.
        """
        if self.before is not None:
            back = self.before[:3, :3].T
            step = pose(back @ guess[:3, :3], back @ (guess[:3, 3] - self.before[:3, 3]))
            self.odometry.last_delta = step
        self.before = guess
        self.odometry.register_frame(points.astype(np.float64), np.zeros(0))
        return self.odometry.last_pose.copy()


def levelled(poses: np.ndarray, upward: np.ndarray) -> np.ndarray:
    """Poses in axes whose z points up. upward: direction away from the ground at every pose, vehicle axes (n x 3)."""
    up = np.median(np.einsum("nij,nj->ni", poses[:, :3, :3], upward), 0)
    turn = Rotation.align_vectors([UP], [up / np.linalg.norm(up)])[0].as_matrix()
    out = poses.copy()
    out[:, :3, :3], out[:, :3, 3] = turn @ poses[:, :3, :3], poses[:, :3, 3] @ turn.T
    return out


class ScanMap:
    """All scans of a drive on the true path."""

    def __init__(self, times: np.ndarray, poses: np.ndarray, clouds: list[np.ndarray]) -> None:
        """times: of the scans. poses: of the vehicle (n x 4 x 4). clouds: straightened scans in vehicle axes."""
        self.times, self.clouds = times, clouds
        self.poses = poses.astype(np.float32)
        self.ready: dict[int, np.ndarray] = {}

    def around(self, time: float, seconds: float) -> list[np.ndarray]:
        """Scans that were made within some seconds before or after a time, on the true path."""
        near = np.flatnonzero(np.abs(self.times - time) < seconds)
        self.ready = {i: self.ready[i] if i in self.ready else moved(self.clouds[i], self.poses[i]) for i in near}
        return list(self.ready.values())


def scans_in_image(
    scans: ScanMap,
    time: float,
    camera: np.ndarray,
    lens: np.ndarray,
    nearest: float,
    seconds: float = 1.05,
    deeper: float = 1.1,
) -> np.ndarray:
    """Depth map (320 x 512) of all scans within some seconds of an image.

    camera: pose of the camera on the true path. nearest, deeper: see lidar_image().
    """
    points = np.concatenate(scans.around(time, seconds))
    return lidar_image((points - camera[:3, 3]) @ camera[:3, :3], lens, nearest, window=7, deeper=deeper)


def ground_beside_wheels(scans: ScanMap, times: np.ndarray, vehicles: np.ndarray, zone: tuple) -> np.ndarray:
    """Height of the lidar ground beside the wheels over the origin of the vehicle axes, for every tenth image, metres.

    vehicles: poses of the vehicle at the images. zone: farthest |x|, smallest and largest |y|, smallest and largest z.
    """
    ahead, inner, outer, low, high = zone
    out = []
    for time, vehicle in zip(times[::10], vehicles[::10]):
        points = np.concatenate([cloud[::4] for cloud in scans.around(time, 1.5)])
        points = (points - vehicle[:3, 3]) @ vehicle[:3, :3]
        side, z = np.abs(points[:, 1]), points[:, 2]
        beside = (np.abs(points[:, 0]) < ahead) & (side > inner) & (side < outer) & (z > low) & (z < high)
        out.append(np.median(z[beside]) if beside.sum() > 60 else np.nan)
    return np.array(out)


# ------------------------------------------------------------------------------------------ points in the images


def lidar_image(
    points: np.ndarray, lens: np.ndarray, nearest: float, window: int = 0, deeper: float = 1.1
) -> np.ndarray:
    """Depth of points (n x 3, camera axes) in an image of 320 x 512, 0 where there is none.

    The nearest point of a pixel counts, and only points farther than `nearest` metres. A pixel that is more than
    `deeper` times as far away as the nearest one in the window around it is seen through a gap in something nearer. It
    is taken out. window: pixels, 0 keeps them all.
    """
    points = points[points[:, 2] > nearest]
    z = points[:, 2]
    x, y = lens[0, 0] * points[:, 0] / z + lens[0, 2], lens[1, 1] * points[:, 1] / z + lens[1, 2]
    inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    x, y, z = x[inside].astype(int), y[inside].astype(int), z[inside]
    order = np.argsort(-z)
    depth = np.zeros((HEIGHT, WIDTH), np.float32)
    depth[y[order], x[order]] = z[order]
    if window:
        known = np.where(depth > 0, depth, 1e3).astype(np.float32)
        depth[depth > cv2.erode(known, np.ones((window, window), np.uint8)) * deeper] = 0
    return depth


def points_of(depth: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Points (n x 3, camera axes) in the middle of all pixels that have a depth."""
    v, u = np.nonzero(depth)
    z = depth[v, u].astype(np.float64)
    return np.stack([(u + 0.5 - lens[0, 2]) / lens[0, 0] * z, (v + 0.5 - lens[1, 2]) / lens[1, 1] * z, z], 1)


@dataclass(frozen=True)
class Mounting:
    """Correction of the published poses of a lidar and a camera.

    Two images about 2 m apart give the distance of the ground without the lidar, and the direction of travel in the
    image. The four numbers make the lidar and the true path agree with that. They were solved on drives that are not
    judged with them.
    """

    lift: float  # metres, the lidar points move up by this in the axes of the camera
    tilt: float  # degrees, and they turn down by this
    up: float  # degrees, before the correction the true path points further up than the images say
    left: float  # degrees, and further left

    def corrected_depth(self, depth: np.ndarray, lens: np.ndarray) -> np.ndarray:
        """Depth map with the moved points."""
        x, y, z = points_of(depth, lens).T
        tilt = np.radians(self.tilt)
        return lidar_image(np.stack([x, y - self.lift + tilt * z, z - tilt * y], 1), lens, nearest=0.2)

    def corrected_camera(self, camera: np.ndarray) -> np.ndarray:
        """Pose of the camera in the vehicle (4 x 4) with the turned axes."""
        up, left = np.radians([self.up, self.left])
        u, _, v = np.linalg.svd(np.array([[1, 0, -left], [0, 1, -up], [left, up, 1.0]]))
        return camera @ pose(u @ v, np.zeros(3))


# ------------------------------------------------------------------------------------------------ images and the file


def cut_out(lens: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, int, int]:
    """How an image is made 512 pixels wide and cut to 320 rows, with more ground than sky.

    lens: 3 x 3 for the full image. size: its width and height. Returns the lens of the small image, the number of rows
    before the cut, and the first row that is kept.
    """
    focal = lens[0, 0] * WIDTH / size[0]
    rows = int(round(size[1] * focal / lens[1, 1]))
    first = int((rows - HEIGHT) * 0.83)
    if first < 0:
        raise ValueError(f"an image of {size[0]} x {size[1]} pixels is too wide")
    centre = lens[0, 2] * WIDTH / size[0], lens[1, 2] * rows / size[1] - first
    return np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1]]), rows, first


class SmallImages:
    """Makes the finished images of 512 x 320 pixels, without distortion, with more ground than sky."""

    def __init__(
        self,
        lens: np.ndarray,
        distortion: np.ndarray,
        size: tuple[int, int],
        fisheye: bool = False,
        first_pixel: float = 0.5,
    ) -> None:
        """lens (3 x 3), distortion, size (width, height): of the full images. fisheye: model `equidistant`.

        first_pixel: 0.5 if the lens puts the middle of the first pixel at 0, as calibration programs do.
        """
        scale = max(WIDTH / size[0], HEIGHT / size[1])
        focal = 0.5 * (lens[0, 0] + lens[1, 1]) * scale
        left, above = 0.5 * (size[0] * scale - WIDTH), 0.83 * (size[1] * scale - HEIGHT)
        x, y = lens[0, 2] * scale - left, lens[1, 2] * scale - above
        shift = first_pixel * scale
        self.lens = np.array([[focal, 0, x + shift], [0, focal, y + shift], [0, 0, 1]])
        large = np.diag([3.0, 3, 1]) @ self.lens  # made three times as large first, so that nothing flickers
        large[:2, 2] -= first_pixel
        module = cv2.fisheye if fisheye else cv2
        rotation = np.eye(3) if fisheye else None
        self.maps = module.initUndistortRectifyMap(
            lens, distortion, rotation, large, (3 * WIDTH, 3 * HEIGHT), cv2.CV_32FC1
        )

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Coded bytes of the finished image. image: blue, green and red, or grey."""
        image = cv2.remap(image, *self.maps, cv2.INTER_LINEAR)
        return jpeg(cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))


def jpeg(image: np.ndarray) -> np.ndarray:
    """Coded bytes of an image (blue, green, red, or grey)."""
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel()


class DriveFile:
    """Collects the images and the lidar depth of a drive and writes the file. docs/DATA.md explains its fields."""

    def __init__(self, path: Path, lens: np.ndarray, camera: np.ndarray, mounting: Mounting | None = None) -> None:
        """lens: 3 x 3 of the finished images. camera: pose in the vehicle. mounting: correction of the lidar."""
        self.path, self.lens, self.mounting = path, lens, mounting
        self.camera = mounting.corrected_camera(camera) if mounting else camera
        self.images: list[np.ndarray] = []
        self.pixels: list[np.ndarray] = []
        self.depths: list[np.ndarray] = []

    def add(self, image: np.ndarray, depth: np.ndarray | None = None) -> None:
        """image: coded bytes. depth: 320 x 512, metres, 0 where the lidar has no point. None: there is no lidar."""
        self.images.append(image)
        if depth is None:
            return
        if self.mounting:
            depth = self.mounting.corrected_depth(depth.astype(np.float16), self.lens)
        self.pixels.append(np.flatnonzero(depth).astype(np.uint32))
        self.depths.append(depth.ravel()[self.pixels[-1]].astype(np.float16))

    def save(
        self,
        times: np.ndarray,
        own: tuple[np.ndarray, np.ndarray],
        true: tuple[np.ndarray, np.ndarray] | None = None,
        **more,
    ) -> None:
        """Writes the file. times: of the images. own, true: attitudes (n x 3 x 3) and path (n x 3) of the vehicle.

        more: other fields. `top` (height of the origin of the vehicle axes over the ground) and `track` are needed.
        """
        fields = dict(J=np.concatenate(self.images), Jo=starts(self.images))
        fields |= dict(t=times, K=self.lens, Tc=self.camera, Rv=own[0], pv=own[1]) | more
        fields["Qv"] = cameras_on_path(*own, self.camera)
        if true is not None:
            fields |= dict(Si=np.concatenate(self.pixels), Sd=np.concatenate(self.depths), So=starts(self.pixels))
            fields |= dict(Rb=true[0], pg=true[1], Qt=cameras_on_path(*true, self.camera))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = self.path.with_name(self.path.name + ".part")
        with open(unfinished, "wb") as file:
            np.savez(file, **fields)
        unfinished.replace(self.path)  # a file with the right name is always complete
        print(describe(self.path.stem, fields))


def starts(parts: list[np.ndarray]) -> np.ndarray:
    """First entry of every part when all parts stand one after the other, and the end of the last one."""
    return np.r_[0, np.cumsum([len(part) for part in parts])]


def describe(name: str, fields: dict, steps: int = 10) -> str:
    """One line about a finished drive: own motion against the true one over some images."""
    text = (
        f"{name}: {len(fields['t'])} images, {driven_distance(fields['pv'])[-1]:.0f} m by the wheels, camera "
        f"{fields['top'] + fields['Tc'][2, 3]:.2f} m over the ground, focal length {fields['K'][0, 0]:.0f} pixels"
    )
    if "pg" not in fields:
        return text
    own, true = [np.linalg.norm(path[steps:] - path[:-steps], axis=1) for path in (fields["pv"], fields["pg"])]
    drives = true > 0.6
    turns = [np.einsum("nji,njk->nik", turn[:-steps], turn[steps:]) for turn in (fields["Rb"], fields["Rv"])]
    off = np.degrees((Rotation.from_matrix(turns[0]).inv() * Rotation.from_matrix(turns[1])).magnitude())
    points = len(fields["Si"]) / len(fields["t"])
    return text + (
        f" | own distance / true distance {np.median(own[drives] / true[drives]):.3f}, own turn off by "
        f"{np.median(off):.2f} degrees over {steps} images | {points:.0f} lidar points per image"
    )
