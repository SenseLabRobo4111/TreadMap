"""A simulated robot with the topics of the real one, for tests without the robot.

    ros2 run treadmap_robot simrobot --course 3

It listens to the commands of the guard and sends images (without content), inertial data, speed of the tracks and scans
of the lidar. The network `truth` gives the true ground of the same course. How the drive ends is written to
$TREADMAP_SIM/result.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix, PointCloud2, PointField
from std_msgs.msg import String

from . import messages as m
from .drives import read_points
from .settings import Settings
from .simworld import Robot, World


class SimRobot(Node):
    STEP = 0.005  # seconds, one inertial reading

    def __init__(self, course: int, slip: float, seconds: float, things: dict):
        super().__init__("simrobot")
        self.settings = Settings()
        t = self.settings.topics
        self.folder = Path(os.environ["TREADMAP_SIM"])
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "world.json").write_text(json.dumps(dict(seed=course, **things)))
        self.world = World(course, **things)
        self.robot, self.random = Robot(self.world, self.settings, slip), np.random.default_rng(course)
        self.poses = open(self.folder / "poses.bin", "wb")
        self.trace: list[list[float]] = []
        self.longest, self.result = seconds, None
        make, sensor = self.create_publisher, m.SENSOR
        self.imu, self.tracks = make(Imu, t.imu, sensor), make(TwistStamped, t.tracks, sensor)
        self.image, self.info = make(Image, t.image, sensor), make(CameraInfo, t.camera_info, sensor)
        self.lidar = make(PointCloud2, t.lidar, sensor)
        self.fixes = [make(NavSatFix, name, sensor) for name in ("/gnss/fix", "/position")]  # one without a telling name
        stamped = t.command_type == "TwistStamped"
        self.create_subscription(TwistStamped if stamped else Twist, t.command,
                                 lambda x: self.on_command(x.twist if stamped else x), m.NEWEST)  # fmt: skip
        self.create_subscription(String, "/sim/fault", self.on_fault, m.NEWEST)
        self.quiet: set[str] = set()  # sensors that are switched off
        side, height = np.radians(np.arange(0, 180, 0.2)), np.radians(np.arange(-16, 16))  # the front half
        a, e = np.meshgrid(side, height)
        self.beams = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
        width, height = self.settings.sensors.image_size
        self.picture = self.random.integers(60, 180, (height, width, 3), np.uint8)
        self.last_command, self.offset = -math.inf, self.random.normal(0, 0.003, 3)
        self.before = self.robot.attitude.copy()
        self.tipping: float | None = None
        self.begin, self.n = time.time(), 0
        self.first_command: float | None = None
        self.create_timer(self.STEP, self.tick)

    def on_command(self, x: Twist) -> None:
        self.last_command = time.time()
        if x.linear.x > 0 and self.first_command is None:
            self.first_command = time.time()
        self.robot.command(x.linear.x, x.angular.z)

    def on_fault(self, x: String) -> None:
        """For the tests of the guard: a sensor goes silent, a wall appears 1.2 m in front, or the robot tips over."""
        r, w = self.robot, self.world
        if x.data == "wall":
            gx = np.arange(w.surface.shape[0]) * 0.025 - 6.0 + 0.0125
            gy = np.arange(w.surface.shape[1]) * 0.025 - 9.0 + 0.0125
            ahead = (gx[:, None] - r.x) * math.cos(r.yaw) + (gy[None] - r.y) * math.sin(r.yaw)
            side = -(gx[:, None] - r.x) * math.sin(r.yaw) + (gy[None] - r.y) * math.cos(r.yaw)
            w.surface = np.where((ahead > 1.6) & (ahead < 1.8) & (np.abs(side) < 0.6), w.surface + 1.2, w.surface).astype(np.float32)
        elif x.data == "tilt":
            self.tipping = 0.0
        else:
            self.quiet.add(x.data)

    def tick(self) -> None:
        """Makes up for lost time, so that the simulated clock is the real one."""
        now = time.time()
        while self.begin + (self.n + 1) * self.STEP <= now:
            self.n += 1
            self.step(self.begin + self.n * self.STEP)

    def stamp(self, out, t: float):
        out.header.stamp.sec, out.header.stamp.nanosec = int(t), int((t % 1) * 1e9)
        return out

    def step(self, t: float) -> None:
        r, s, n = self.robot, self.settings, self.n
        if t - self.last_command > 0.5:  # the chassis stops by itself when no command comes
            r.command(0.0, 0.0)
        r.step(self.STEP)
        if self.tipping is not None:  # 40 degrees per second to the side
            self.tipping = min(self.tipping + 40 * self.STEP, 35.0)
            r.attitude = r.attitude @ Rotation.from_euler("x", self.tipping, degrees=True).as_matrix()
        turn = Rotation.from_matrix(self.before.T @ r.attitude).as_rotvec() / self.STEP
        self.before = r.attitude.copy()
        turn = s.imu.T @ turn + self.offset + self.random.normal(0, 0.003, 3)
        push = s.imu.T @ (r.attitude.T @ [0, 0, 9.81]) + self.random.normal(0, 0.15, 3)
        x = self.stamp(Imu(), t)
        x.angular_velocity.x, x.angular_velocity.y, x.angular_velocity.z = map(float, turn)
        x.linear_acceleration.x, x.linear_acceleration.y, x.linear_acceleration.z = map(float, push)
        if "imu" not in self.quiet:
            self.imu.publish(x)
        if n % 2 == 0:
            np.r_[t, r.pose()[:3].ravel()].astype(np.float64).tofile(self.poses)
            self.poses.flush()
        if n % 4 == 0:
            x = self.stamp(TwistStamped(), t)
            x.twist.linear.x = float(r.speed * s.vehicle.tracks_over_true_way)
            x.twist.angular.z = float(r.turn)
            if "tracks" not in self.quiet:
                self.tracks.publish(x)
            self.judge(t)
        if n % 40 == 0:
            self.satellites(t)
        if n % 16 == 0:  # 12 images per second are enough here
            self.look(t) if "images" not in self.quiet else None
        if n % 20 == 0 and "lidar" not in self.quiet:
            self.scan(t)

    def satellites(self, t: float) -> None:
        """A made-up receiver at a made-up place in the ocean, antenna 0.3 m behind the middle and 0.6 m high."""
        p = self.robot.place + self.robot.attitude @ [-0.3, 0.0, 0.6] + self.random.normal(0, 0.01, 3)
        x = self.stamp(NavSatFix(), t)
        x.latitude, x.longitude = 10.0 + p[1] / 110608.0, -30.0 + p[0] / 109639.0
        x.altitude, x.status.status = float(p[2]), 2
        x.position_covariance = [1e-4, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 4e-4]
        for out in self.fixes:
            out.publish(x)

    def look(self, t: float) -> None:
        t -= self.settings.sensors.image_after_imu
        x = self.stamp(Image(), t)
        x.height, x.width, x.step = self.picture.shape[0], self.picture.shape[1], self.picture.shape[1] * 3
        x.encoding, x.data = "rgb8", array("B", self.picture.tobytes())
        self.image.publish(x)
        i = self.stamp(CameraInfo(), t)
        fx, fy, cx, cy = self.settings.sensors.lens
        i.height, i.width, i.k = x.height, x.width, [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        i.d = [0.0] * 5
        self.info.publish(i)

    def scan(self, t: float) -> None:
        pose = self.robot.pose() @ self.settings.lidar
        way = self.world.cast(pose[:3, 3], self.beams @ pose[:3, :3].T, 25.0)
        points = (self.beams * way[:, None])[way > 0].astype(np.float32)
        x = self.stamp(PointCloud2(), t)
        x.fields = [PointField(name=a, offset=4 * k, datatype=7, count=1) for k, a in enumerate("xyz")]
        x.height, x.width, x.point_step, x.row_step, x.is_dense = 1, len(points), 12, 12 * len(points), True
        x.data = array("B", points.tobytes())
        self.lidar.publish(x)

    def judge(self, t: float) -> None:
        """How the drive goes."""
        r, w = self.robot, self.world
        self.trace.append([t - self.begin, r.x, r.y, r.yaw, r.speed, r.turn])
        if self.result:
            return
        far = float(np.hypot(*(w.goal - [r.x, r.y])))
        hit, driven = r.hit(), 0.0 if self.first_command is None else t - self.first_command
        end = ""
        if hit:
            end = hit
        elif far < self.settings.planner.arrived + 0.3 and abs(r.speed) < 0.02 and driven > 5:
            end = "arrived"
        elif w.aside(r.x, r.y) > w.half_width + 0.3:
            end = "left the corridor"
        elif t - self.begin > self.longest:
            end = "too long"
        if end:
            self.result = dict(course=w.seed, end=end, seconds=round(driven, 1), to_goal=round(far, 2), x=round(r.x, 2),
                               y=round(r.y, 2), tilt=round(r.largest_tilt, 1))  # fmt: skip
            np.save(self.folder / "trace.npy", np.array(self.trace))
            (self.folder / "result.json").write_text(json.dumps(self.result))
            self.get_logger().info(f"END {self.result}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--course", type=int, default=1)
    parser.add_argument("--slip", type=float, default=0.0, help="share of the way that the tracks lose")
    parser.add_argument("--seconds", type=float, default=150.0)
    parser.add_argument("--stones", type=int, default=14)
    parser.add_argument("--trunks", type=int, default=4)
    parser.add_argument("--route", default="", help="points of a winding route, for example '8 1.5 / 15 -2 / 24 0'")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = SimRobot(args.course, args.slip, args.seconds, dict(stones=args.stones, trunks=args.trunks, route=read_points(args.route) if args.route else []))

    def end(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, end)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        np.save(node.folder / "trace.npy", np.array(node.trace))
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
