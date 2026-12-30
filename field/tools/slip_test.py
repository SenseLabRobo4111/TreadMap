#!/usr/bin/env python3
"""Does this ground let the tracks slip? One minute per place, nothing is recorded, nothing is sent to the robot.

    source /opt/ros/humble/setup.bash
    python3 slip_test.py

1. Mark the place of the robot on the ground. Press Enter.
2. Drive about 10 m straight ahead with the remote control and stop. Press Enter.
3. Measure with a tape how far the robot really came, and type it in.

这块地会不会让履带打滑？每个地方一分钟，不录数据，也不会向车发指令。
1. 在地上标出车的位置，按回车。 2. 用遥控器往前直开约 10 米，停下，按回车。 3. 用卷尺量车实际走了多远，输入进去。
"""

import argparse
import threading
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class Tracks(Node):
    """Adds up the way of the tracks."""

    def __init__(self, topic: str) -> None:
        super().__init__("slip_test")
        self.way, self.last, self.count = 0.0, None, 0
        self.create_subscription(TwistStamped, topic, self.take, qos_profile_sensor_data)

    def take(self, x: TwistStamped) -> None:
        now = x.header.stamp.sec + x.header.stamp.nanosec * 1e-9
        if self.last is not None:
            self.way += x.twist.linear.x * min(max(now - self.last, 0.0), 0.2)
        self.last, self.count = now, self.count + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="/chassis/velocity")
    parser.add_argument("--firm", type=float, default=0.928, help="way of the tracks over the true way on firm ground, for this robot")
    args = parser.parse_args()
    rclpy.init()
    node, executor = Tracks(args.topic), SingleThreadedExecutor()
    executor.add_node(node)
    listen = threading.Thread(target=executor.spin, daemon=True)
    listen.start()
    time.sleep(2.0)
    if not node.count:
        print(f"Nothing comes on {args.topic}. Is the driver of the chassis running?  收不到履带速度，底盘驱动开了吗？")
        return
    try:
        while True:
            input("\nMark the place of the robot, then Enter.  标好车的位置，按回车：")
            begin = node.way
            input("Drive about 10 m straight ahead, stop, then Enter.  往前直开约 10 米，停下，按回车：")
            tracks = (node.way - begin) / args.firm
            if tracks < 3:
                print(f"  only {tracks:.1f} m, please drive further  只有 {tracks:.1f} 米，太短，重来")
                continue
            true = None
            while true is None:
                try:
                    true = float(input("How far did the robot really come, in metres?  实际走了多少米？ ").replace(",", "."))
                except ValueError:
                    print("  a number, please  请输入数字")
            slip = 100 * (1 - true / tracks)
            print(f"  tracks {tracks:.2f} m, robot {true:.2f} m, slip {slip:.0f} %  打滑 {slip:.0f}%")
            if slip >= 10:
                print("  GOOD PLACE for the drives  打滑明显，是好场地")
            elif slip >= 5:
                print("  usable, look for something softer or steeper  还行，能找更软或更陡的更好")
            else:
                print("  the tracks hardly slip here  这里几乎不打滑，比不出高下")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        executor.shutdown()
        listen.join(2)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
