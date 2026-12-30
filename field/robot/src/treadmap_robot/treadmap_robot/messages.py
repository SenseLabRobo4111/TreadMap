"""Between ROS messages and numpy. Texts with several values are sent as JSON in std_msgs/String, so that the package
needs no messages of its own and a recording can be read everywhere."""

from __future__ import annotations

import json

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

SENSOR = qos_profile_sensor_data  # takes data from every kind of publisher, drops old ones
# Inertial data and track speed: every single reading counts for the own path. They wait here while the program is busy.
EVERY = QoSProfile(depth=500, reliability=ReliabilityPolicy.BEST_EFFORT)
NEWEST = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)  # commands and states
KEPT = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

ORDER = "/drive/order"  # run manager: the drive that is open
BUTTON = "/drive/button"  # button node: dead-man button
STOP = "/drive/stop"  # anybody: emergency stop, std_msgs/Bool
ALIVE = "/eye/alive"  # eye: sign of life of the network
WAYS = "/eye/ways"  # eye: cost of all ways, foretold sinkage, computing times
GROUND = "/eye/ground"  # eye: height map of the ground around the robot
PATH = "/eye/path"  # eye: own path, nav_msgs/Odometry
PLAN = "/planner/plan"  # planner: speed and turn rate, 20 per second, and the way behind it
GUARD = "/guard/state"  # guard: passes or stops, and why

TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}  # datatypes of a PointCloud2


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def pack(values: dict) -> String:
    def plain(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    return String(data=json.dumps(values, default=plain))


def unpack(message: String) -> dict:
    return json.loads(message.data)


def cloud_points(message) -> np.ndarray:
    """x, y and z of a PointCloud2, n x 3, only the points with a number."""
    order = ">" if message.is_bigendian else "<"
    places = {f.name: (order + TYPES[f.datatype], f.offset) for f in message.fields if f.name in "xyz"}
    layout = np.dtype(
        dict(
            names=list("xyz"),
            formats=[places[a][0] for a in "xyz"],
            offsets=[places[a][1] for a in "xyz"],
            itemsize=message.point_step,
        )
    )
    rows = np.frombuffer(message.data, layout, count=message.width * message.height)
    points = np.stack([rows[a] for a in "xyz"], 1).astype(np.float32)
    return points[np.isfinite(points).all(1) & (points != 0).any(1)]


def image_rgb(message) -> np.ndarray:
    """Image, rows x columns x (red, green, blue)."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(message.encoding.lower())
    if channels is None:
        raise ValueError(f"images of the kind {message.encoding} are not known here, set the camera to rgb8")
    data = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
    image = data[:, : channels * message.width].reshape(message.height, message.width, channels)
    if channels == 1:
        return np.repeat(image, 3, 2)
    return image[:, :, :3][:, :, ::-1] if message.encoding.lower().startswith("bgr") else image[:, :, :3]
