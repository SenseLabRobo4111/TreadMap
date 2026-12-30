"""Connects the eye (eye.py) with ROS and starts the process of the chosen network.

    ros2 run treadmap_robot eye --net treadmap | pi3x | mapanything
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from array import array

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import String

from . import messages as m
from .eye import Eye
from .guard_node import log_folder
from .nets.client import NetProcess, network_settings
from .settings import Settings, config_file


class EyeNode(Node):
    def __init__(self, name: str, changes: dict, device: str = "cuda"):
        super().__init__("eye")
        self.settings, t = Settings(), None
        t = self.settings.topics
        v = self.settings.vehicle
        self.name, self.stand_in = name, os.environ.get("TREADMAP_TEST_NET", "")  # only for tests of the run manager
        name = self.stand_in or name
        part = network_settings(config_file("networks.yaml"), name, **changes)
        margin = 0.10  # the foot print of the planner, bunker() in planner.py
        part["vehicle"] = dict(length=v.front + v.rear + 2 * margin, width=2 * v.half_width + 2 * margin,
                               wheelbase=v.contact_length, track=2 * v.half_track, wheel_width=v.track_width,
                               wheel_diameter=3 * v.step, clearance=v.clearance)  # fmt: skip
        if name == "treadmap" or part.get("with_travel"):
            from .travel import import_treadmap

            import_treadmap(part.get("treadmap_code") or part["code"][0])
        self.network = NetProcess(name, part, log_folder() / f"network_{name}.log", device)
        self.eye = Eye(self.settings, self.network, part, self.on_result, self.get_logger().error)
        self.lens_fault, self.lens_seen = "", False
        self.alive = self.create_publisher(String, m.ALIVE, m.NEWEST)
        self.ways = self.create_publisher(String, m.WAYS, m.NEWEST)
        self.ground = self.create_publisher(Image, m.GROUND, m.NEWEST)
        self.depth = self.create_publisher(Image, "/eye/depth", m.NEWEST)
        self.path = self.create_publisher(Odometry, m.PATH, m.NEWEST)
        listen = self.create_subscription
        listen(Image, t.image, self.on_image, m.SENSOR)
        listen(CameraInfo, t.camera_info, self.on_info, m.SENSOR)
        listen(Imu, t.imu, self.on_imu, m.EVERY)
        listen(TwistStamped, t.tracks, self.on_tracks, m.EVERY)
        listen(String, m.PLAN, self.on_plan, m.NEWEST)
        listen(String, m.ORDER, self.on_order, m.KEPT)
        self.create_timer(0.05, self.tell)
        self.count = 0

    # what arrives

    def on_image(self, x: Image) -> None:
        self.eye.take_image(m.seconds(x.header.stamp), lambda: m.image_rgb(x))

    def on_info(self, x: CameraInfo) -> None:
        """The lens has to be the one of the calibration."""
        if self.lens_seen:
            return
        self.lens_seen = True
        want, size = self.eye.lens, tuple(self.settings.sensors.image_size)
        if (x.width, x.height) != size or np.abs(np.array(x.k).reshape(3, 3) - want).max() > 1.0 or np.any(np.abs(x.d) > 1e-3):
            self.lens_fault = f"the camera is set to {x.width} x {x.height} with another lens, the calibration belongs to {size[0]} x {size[1]}"  # fmt: skip

    def on_imu(self, x: Imu) -> None:
        w, a = x.angular_velocity, x.linear_acceleration
        self.eye.take_imu(m.seconds(x.header.stamp), np.array([w.x, w.y, w.z]), np.array([a.x, a.y, a.z]))

    def on_tracks(self, x: TwistStamped) -> None:
        self.eye.take_tracks(m.seconds(x.header.stamp), x.twist.linear.x)
        self.tell_path(x.header.stamp)

    def on_plan(self, x: String) -> None:
        d = m.unpack(x)
        if d.get("row"):
            self.eye.take_plan(d["run"], d["row"], d["way"])

    def on_order(self, x: String) -> None:
        d = m.unpack(x)
        if d.get("open"):
            if self.eye.run != d["run"]:
                self.eye.open(d["run"])
        else:
            self.eye.close()

    # what goes out

    def tell(self) -> None:
        """Sign of life for the guard, 20 times a second."""
        fine, text = self.eye.state()
        if self.lens_fault:
            fine, text = False, self.lens_fault
        e, newest = self.eye, self.eye.newest
        self.alive.publish(m.pack(dict(
            fine=fine, text=text, net=self.name, test=self.stand_in, run=e.run, loaded=self.network.loaded, keys=e.key_count,
            way=round(e.way, 2), ground_way=None if newest is None else round(newest.way, 2), memory=round(e.memory, 1),
            seconds={k: round(v, 3) for k, v in dict(e.seconds).items()}, sinkage=round(e.sinkage, 3),
        )))  # fmt: skip

    def tell_path(self, stamp) -> None:
        """Own path since the start of the drive, x ahead and y to the left of the start."""
        self.count += 1
        if self.count % 2 or not self.eye.path.moving:
            return
        with self.eye.guard:
            attitude, place, _ = self.eye.pose()
            course, heading = self.eye.on_course(attitude, place)
        out = Odometry()
        out.header.stamp, out.header.frame_id, out.child_frame_id = stamp, "start", "base_link"
        p, q = out.pose.pose.position, out.pose.pose.orientation
        p.x, p.y, p.z = float(course[0]), float(course[1]), float(place[2])
        q.z, q.w = math.sin(heading / 2), math.cos(heading / 2)
        out.twist.twist.linear.x, out.twist.twist.angular.z = float(self.eye.path.speed), float(self.eye.path.turn_rate)
        self.path.publish(out)

    def on_result(self, name: str, d: dict) -> None:
        """Called by the threads of the eye."""
        if name == "ways":
            self.ways.publish(m.pack(d))
            return
        out = Image()
        stamp = d["time"] - self.settings.sensors.image_after_imu  # clock of the camera again
        out.header.stamp.sec, out.header.stamp.nanosec = int(stamp), int((stamp % 1) * 1e9)
        if name == "ground":  # heights in metres, rows ahead, columns to the left, corner in the frame
            values, out.encoding = np.ascontiguousarray(d["map"], np.float32), "32FC1"
            out.header.frame_id = f"own_path corner {d['corner'][0]:.2f} {d['corner'][1]:.2f} cell {d['cell']}"
            publisher = self.ground
        else:  # depth in millimetres
            values, out.encoding = np.clip(d["depth"] * 1000, 0, 65535).astype(np.uint16), "16UC1"
            out.header.frame_id = "center_color_optical_frame 512 x 320"
            publisher = self.depth
        out.height, out.width = values.shape
        out.step = values.strides[0]
        out.data = array("B", values.tobytes())
        publisher.publish(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", required=True, help="treadmap, pi3x or mapanything")
    parser.add_argument("--set", nargs="*", default=[], metavar="name=value", help="other settings, only for tests")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = EyeNode(args.net, dict(x.split("=", 1) for x in args.set), args.device)

    def end(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, end)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.eye.end()
        node.destroy_node()
        rclpy.try_shutdown()
        time.sleep(0.1)


if __name__ == "__main__":
    main()
