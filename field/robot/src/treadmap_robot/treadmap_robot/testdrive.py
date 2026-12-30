"""A slow drive straight ahead or in a curve, without network and without the list. For the checks before the first drive.

    ros2 run treadmap_robot test_drive                    5 m straight ahead at 0.2 m/s
    ros2 run treadmap_robot test_drive --curve 0.4        a curve to the left (negative: to the right)

All rules of the guard are in force: button, lidar, tilt, corridor. This program looks at nothing itself.
"""

from __future__ import annotations

import argparse
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from . import messages as m


class TestDrive(Node):
    def __init__(self, speed: float, curve: float, metres: float):
        super().__init__("test_drive")
        self.speed, self.curve, self.metres = speed, curve, metres
        self.run = time.strftime("test-%H%M%S")
        self.order = self.create_publisher(String, m.ORDER, m.KEPT)
        self.alive = self.create_publisher(String, m.ALIVE, m.NEWEST)
        self.plan = self.create_publisher(String, m.PLAN, m.NEWEST)
        self.state: dict = {}
        self.create_subscription(String, m.GUARD, lambda x: setattr(self, "state", m.unpack(x)), m.NEWEST)
        self.shown = ""

    def alone(self) -> bool:
        return self.count_publishers(m.PLAN) == 1 and self.count_publishers(m.ALIVE) == 1

    def open(self, yes: bool) -> None:
        self.order.publish(m.pack(dict(run=self.run, open=yes, points=[[self.metres, 0.0]], half_width=3.0, seconds=120.0)))

    def tell(self) -> bool:
        """Sends what the eye and the planner would send. Returns whether the drive goes on."""
        s = self.state
        there = s.get("run") == self.run and abs(s.get("ahead", 0)) + abs(s.get("left", 0)) > self.metres
        speed = 0.0 if there else self.speed
        self.alive.publish(m.pack(dict(fine=True, text="test drive", net="none", run=self.run)))
        self.plan.publish(m.pack(dict(run=self.run, state="test", speed=speed, turn=speed * self.curve, age=0.0, row=None, way=0.0)))
        text = "drives" if s.get("passes") else "stands: " + s.get("text", "the guard does not run")
        text += f" | {s.get('ahead', 0):.1f} m ahead, {s.get('left', 0):+.1f} m left, tracks {s.get('tracks', 0):.2f} m/s"
        if text != self.shown:
            print(f"\r  {text:<100}", end="", flush=True)
            self.shown = text
        return not there


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speed", type=float, default=0.2, help="m/s, at most 0.3")
    parser.add_argument("--curve", type=float, default=0.0, help="1/m, left is positive, at most 0.5")
    parser.add_argument("--metres", type=float, default=5.0)
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = TestDrive(min(max(args.speed, 0.0), 0.3), min(max(args.curve, -0.5), 0.5), min(args.metres, 20.0))
    time.sleep(1.0)
    try:
        if not node.alone():
            sys.exit("the drives program is running, end it first")
        node.open(True)
        print("Hold the button to drive. Ctrl+C ends the test.")
        end = time.monotonic() + 180
        while node.tell() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.open(False)
            time.sleep(0.2)
            node.destroy_node()
            rclpy.try_shutdown()
        print("\nended")


if __name__ == "__main__":
    main()
