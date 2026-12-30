"""The dead-man button: the robot may only drive while a person holds it.

    ros2 run treadmap_robot button                 gamepad: hold the right shoulder button, B is the emergency stop
    ros2 run treadmap_robot button --keyboard      keyboard: hold the SPACE bar, every other key is the emergency stop

The gamepad is better, because it knows at once when the button is released. A keyboard only repeats a held key: the
robot starts about half a second after the key goes down and stops a fifth of a second after it comes up.
"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import time
import tty

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, String

from . import messages as m
from .settings import Settings

RATE = 20.0  # messages per second


class ButtonNode(Node):
    def __init__(self, source: str):
        super().__init__("button")
        self.settings, self.source = Settings(), source
        self.out = self.create_publisher(String, m.BUTTON, m.NEWEST)
        self.stop = self.create_publisher(Bool, m.STOP, m.NEWEST)
        self.held, self.at = False, -1e9
        if source == "gamepad":
            self.create_subscription(Joy, self.settings.topics.joystick, self.on_joy, m.NEWEST)
            self.create_timer(1 / RATE, self.repeat)

    def tell(self, held: bool) -> None:
        self.out.publish(m.pack(dict(held=held, source=self.source)))

    def emergency(self) -> None:
        for _ in range(3):
            self.stop.publish(Bool(data=True))

    def on_joy(self, x: Joy) -> None:
        b = self.settings.button
        if len(x.buttons) <= max(b.gamepad_hold, b.gamepad_stop):
            self.get_logger().error(f"this gamepad has {len(x.buttons)} buttons only, look at `button` in robot.yaml", throttle_duration_sec=5)  # fmt: skip
            return
        self.held, self.at = x.buttons[b.gamepad_hold] == 1, time.monotonic()
        if x.buttons[b.gamepad_stop] == 1:
            self.held = False
            self.emergency()
        self.tell(self.held)

    def repeat(self) -> None:
        """A gamepad that is unplugged sends nothing, and then nothing is said here either."""
        if time.monotonic() - self.at < 0.2:
            self.tell(self.held)


class HeldKey:
    """Is a key held? A terminal only sends the letter again and again while the key is down."""

    CLOSE, GONE, NEEDED = 0.15, 0.20, 3  # seconds between two repeats, seconds until released, repeats before it counts

    def __init__(self) -> None:
        self.last, self.count = -1e9, 0

    def press(self, now: float) -> None:
        self.count = self.count + 1 if now - self.last < self.CLOSE else 1
        self.last = now

    def held(self, now: float) -> bool:
        if now - self.last > self.GONE:
            self.count = 0
        return self.count >= self.NEEDED


def keyboard(node: ButtonNode) -> None:
    """Reads the terminal in which the program was started."""
    if not sys.stdin.isatty():
        raise SystemExit("the keyboard button needs a terminal of its own")
    old, key, shown = termios.tcgetattr(sys.stdin), HeldKey(), None
    print("Hold the SPACE bar to drive. Every other key is the emergency stop. Ctrl+C ends the program.")
    try:
        tty.setcbreak(sys.stdin)
        while rclpy.ok():
            if select.select([sys.stdin], [], [], 0.5 / RATE)[0]:
                letters = os.read(sys.stdin.fileno(), 64)  # not sys.stdin.read, which keeps letters back
                if set(letters) - {32}:
                    key.count = 0
                    node.emergency()
                    print("\rEMERGENCY STOP                    ")
                elif letters:
                    key.press(time.monotonic())
            held = key.held(time.monotonic())
            node.tell(held)
            if held != shown:
                print("\rheld, the robot may drive " if held else "\rfree, the robot stands    ", end="", flush=True)
                shown = held
            rclpy.spin_once(node, timeout_sec=0)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        node.tell(False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keyboard", action="store_true", help="hold the SPACE bar instead of a gamepad")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = ButtonNode("keyboard" if args.keyboard else "gamepad")
    time.sleep(1.0)
    if node.count_publishers(m.BUTTON) > 1:
        raise SystemExit("another button program runs already, end it first")
    try:
        keyboard(node) if args.keyboard else rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
