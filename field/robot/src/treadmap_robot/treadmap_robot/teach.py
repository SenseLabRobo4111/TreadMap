"""Teaches a route: a person drives it once with the remote control, Enter stores a point where the robot stands.

    ros2 run treadmap_robot teach                          asks for the place and the route
    ros2 run treadmap_robot teach --site site2 --route A

The program listens to the speed of the tracks and to the inertial unit, it sends nothing. At the end it writes the points
of this route into config/sites.yaml. All three routes of a place begin at the same start mark and in the same
direction. Teach them all BEFORE `drives --plan`.

Set a point only every 6 to 10 m, best where the direct way between two points is blocked by something, so that the
network has to find the way. The first 4 m go straight ahead.
"""

from __future__ import annotations

import argparse
import math
import re
import select
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import TwistStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Imu

from . import messages as m
from .drives import Drives, length_of, points_of, write_safely
from .ownpath import OwnPath
from .settings import Settings, config_file


class Teacher(Node):
    """The own path of the robot, the same as in a drive."""

    def __init__(self) -> None:
        super().__init__("teach")
        self.s = Settings()
        self.lock = threading.Lock()
        self.path = OwnPath(self.s.imu, self.s.vehicle.tracks_over_true_way)
        self.at = -math.inf
        self.create_subscription(Imu, self.s.topics.imu, self.on_imu, m.SENSOR)
        self.create_subscription(TwistStamped, self.s.topics.tracks, self.on_tracks, m.SENSOR)

    def on_imu(self, x: Imu) -> None:
        w, a = x.angular_velocity, x.linear_acceleration
        with self.lock:
            self.path.add_inertial(m.seconds(x.header.stamp), np.array([w.x, w.y, w.z]), np.array([a.x, a.y, a.z]))

    def on_tracks(self, x: TwistStamped) -> None:
        self.at = time.monotonic()
        with self.lock:
            self.path.add_tracks(m.seconds(x.header.stamp), x.twist.linear.x)

    def state(self) -> tuple[bool, float]:
        """Has it started to move, and how long has it stood still at the start?"""
        with self.lock:
            return self.path.moving, self.path.standing_for() if self.path.quiet() else 0.0

    def place(self) -> tuple[float, float, float]:
        """Metres ahead and to the left of the start, and driven metres."""
        with self.lock:
            if not self.path.moving:
                return 0.0, 0.0, 0.0
            first, t = self.path.attitudes[0], self.path.known_until
            yaw, p = math.atan2(first[1, 0], first[0, 0]), self.path.place(t)
            return (math.cos(yaw) * p[0] + math.sin(yaw) * p[1], -math.sin(yaw) * p[0] + math.cos(yaw) * p[1], self.path.way(t))


def put_route(text: str, site: str, route: str, points: list[list[float]], note: str) -> str:
    """The text of sites.yaml with new points for one route. All other rows and all remarks stay as they are."""
    rows, inside, indent, last = text.split("\n"), False, "      ", None
    new = f"{route}: {{points: {[[round(a, 1), round(b, 1)] for a, b in points]}}}   # {note}"
    for i, row in enumerate(rows):
        if re.match(rf"  {re.escape(site)}:\s*(#.*)?$", row):
            inside = True
        elif inside and re.match(r"(  )?\S", row):  # the next site or the next part of the file
            break
        elif inside and (found := re.match(r"(\s{6,})(\w+):\s*\{", row)):
            indent, last = found[1], i
            if found[2] == route:
                rows[i] = indent + new
                return "\n".join(rows)
    if last is None:
        raise ValueError(f"{site} with its routes was not found in sites.yaml")
    rows.insert(last + 1, indent + new)
    return "\n".join(rows)


def store(file: Path, site: str, route: str, points: list[list[float]]) -> None:
    old = file.read_text()
    new = put_route(old, site, route, points, f"taught on {datetime.now():%Y-%m-%d %H:%M}, {length_of(points):.0f} m")
    got = points_of(yaml.safe_load(new)["sites"][site]["routes"][route])  # is it really there?
    assert np.allclose(got, points, atol=0.051), got
    write_safely(file.with_suffix(".yaml.before"), old)
    write_safely(file, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", help="name of the place in sites.yaml, for example site2")
    parser.add_argument("--route", help="name of the route: A, B or C")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    file = config_file("sites.yaml")
    sites = yaml.safe_load(file.read_text())["sites"]
    while args.site not in sites:
        args.site = input("Which place? " + ", ".join(f"{k} = {v['name']}" for k, v in sites.items()) + ": ").strip()
    while not re.fullmatch(r"[A-Z]", args.route or ""):
        args.route = input("Which route? A, B or C: ").strip().upper()
    if Drives().plan:
        sys.exit("The list of drives is made already, a new route would not get into it.")
    rclpy.init()
    node, executor = Teacher(), SingleThreadedExecutor()
    executor.add_node(node)
    listen = threading.Thread(target=executor.spin, daemon=True)
    listen.start()
    points: list[list[float]] = []
    try:
        print(f"Route {args.route} of {args.site}. Put the robot on the ONE start mark of this place, in the direction of the marks.\n"
              "It stands still, nobody touches it.")
        while not node.state()[0] and node.state()[1] < 3:
            text = "no data from the tracks or the inertial unit" if time.monotonic() - node.at > 1 else f"stand still, {node.state()[1]:.0f} of 3 s"
            print(f"\r  {text:<60}", end="", flush=True)
            time.sleep(0.2)
        print("\nDrive the route now. Enter = store a point here (the robot stands), u = take the last one back, q = the last point was the goal.")
        warned = False
        while True:
            ahead, left, way = node.place()
            if not warned and 1.0 < way < 4.0 and abs(left) > 0.7:
                print("\n  CAREFUL: the first 4 m have to be straight, the robot drives them straight ahead later. Better start again.")
                warned = True
            print(f"\r  {ahead:6.1f} m ahead {left:+6.1f} m left {way:6.1f} m driven, {len(points)} points ", end="", flush=True)
            if not select.select([sys.stdin], [], [], 0.2)[0]:
                continue
            said = sys.stdin.readline().strip().lower()
            if said == "q":
                break
            if said == "u":
                print("  taken back:", points.pop() if points else "there is none")
                continue
            ahead, left, _ = node.place()
            before = points[-1] if points else [0.0, 0.0]
            step = math.dist(before, (ahead, left))
            if step < 3:
                print(f"  only {step:.1f} m from the last point, not stored. A point every 6 to 10 m is enough.")
                continue
            points.append([round(ahead, 2), round(left, 2)])
            print(f"  point {len(points)}: {ahead:.1f} m ahead, {left:+.1f} m left, {step:.1f} m from the last one")
        if not points:
            sys.exit("no point, nothing was changed")
        if length_of(points) > 45:
            print(f"  CAREFUL: {length_of(points):.0f} m, the drives are meant for up to 40 m")
        store(file, args.site, args.route, points)
        print(f"route {args.route} of {args.site} has {len(points)} points now, {length_of(points):.0f} m. Written to {file}")
        print("Leave the start marks where they are, one for each track. All routes of this place begin there, in the same direction.")
    except KeyboardInterrupt:
        print("\nended, nothing was changed")
    finally:
        executor.shutdown()
        listen.join(2)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
