"""The only program that sends commands to the robot. All rules are in guard.py.

It starts first and runs all day. It has its own process, so that nothing that happens to the networks or to the
planner can hold it up. If it ends itself, the robot gets no commands any more, and its chassis has to stop by itself.
Every stop is written to stops.csv with its reason.
"""

from __future__ import annotations

import csv
import os
import signal
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Bool, String

from . import messages as m
from .guard import Guard, Order
from .settings import Settings

COLUMNS = ["clock", "run", "reason", "text", "detail", "all_reasons", "ahead_m", "left_m", "tilt_deg", "speed_before", "solid_m",
           "stood_s", "moved_without_us"]  # fmt: skip


def log_folder() -> Path:
    """Folder of the day for everything that is written. The variable TREADMAP_LOG names another one."""
    base = Path(os.environ.get("TREADMAP_LOG", Path.home() / "treadmap_drives"))
    folder = base / datetime.now().strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class StopLog:
    """One line for every stop. It is written when the stop begins and finished when the robot drives again."""

    def __init__(self) -> None:
        self.row: dict | None = None
        self.since = 0.0

    def write(self) -> None:
        file = log_folder() / "stops.csv"
        new = not file.exists()
        with open(file, "a", newline="") as out:
            table = csv.DictWriter(out, COLUMNS)
            if new:
                table.writeheader()
            table.writerow(self.row)

    def begin(self, now: float, state: dict, speed: float) -> None:
        self.end(now)
        self.since = now
        self.row = dict(
            clock=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            run=state["run"],
            reason=state["reason"],
            text=state["text"],
            detail=state["detail"],
            all_reasons=" + ".join(state["reasons"]),
            ahead_m=state["ahead"],
            left_m=state["left"],
            tilt_deg=max(abs(state["roll"]), abs(state["pitch"])),
            speed_before=round(speed, 2),
            solid_m=state["solid"],
            stood_s="",
            moved_without_us="",
        )

    def end(self, now: float, moved: bool = False) -> None:
        """Drives again, or the program ends."""
        if self.row is not None:
            self.row["stood_s"] = round(now - self.since, 1)
            self.row["moved_without_us"] = "yes" if moved else ""
            self.write()
            self.row = None


class GuardNode(Node):
    def __init__(self) -> None:
        super().__init__("guard")
        self.settings = Settings()
        t = self.settings.topics
        self.guard, self.log, self.passes = Guard(self.settings), StopLog(), False
        self.stamped = t.command_type == "TwistStamped"
        kind = TwistStamped if self.stamped else Twist
        self.robot = self.create_publisher(kind, t.command, m.NEWEST)
        self.state = self.create_publisher(String, m.GUARD, m.NEWEST)
        listen = self.create_subscription
        listen(Imu, t.imu, self.on_imu, m.SENSOR)
        listen(TwistStamped, t.tracks, self.on_tracks, m.SENSOR)
        listen(PointCloud2, t.lidar, self.on_lidar, m.SENSOR)
        listen(String, m.BUTTON, self.on_button, m.NEWEST)
        listen(Bool, m.STOP, self.on_stop, m.NEWEST)
        listen(String, m.PLAN, self.on_plan, m.NEWEST)
        listen(String, m.ALIVE, self.on_alive, m.NEWEST)
        listen(String, m.ORDER, self.on_order, m.KEPT)
        self.create_timer(1 / self.settings.guard.rate, self.tick)
        self.create_timer(0.25, self.look_around)
        self.count, self.listeners, self.before, self.moved = 0, 0, 0.0, 0.0
        self.last_state: dict = {}
        self.get_logger().info(f"guard ready, sends to {t.command} ({t.command_type}), settings {self.settings.fingerprint}")

    # what arrives

    def on_imu(self, x: Imu) -> None:
        a, w = x.linear_acceleration, x.angular_velocity
        self.guard.take_imu(
            time.monotonic(), m.seconds(x.header.stamp), np.array([w.x, w.y, w.z]), np.array([a.x, a.y, a.z])
        )

    def on_tracks(self, x: TwistStamped) -> None:
        self.guard.take_tracks(time.monotonic(), m.seconds(x.header.stamp), x.twist.linear.x)

    def on_lidar(self, x: PointCloud2) -> None:
        self.guard.take_lidar(time.monotonic(), m.seconds(x.header.stamp), m.cloud_points(x))

    def on_button(self, x: String) -> None:
        d = m.unpack(x)
        self.guard.take_button(time.monotonic(), d.get("held") is True)

    def on_stop(self, x: Bool) -> None:
        if x.data:
            self.guard.take_emergency()

    def on_plan(self, x: String) -> None:
        try:
            d = m.unpack(x)
            values = float(d["speed"]), float(d["turn"]), float(d["age"]), str(d["run"])
        except (ValueError, KeyError, TypeError):
            values = float("nan"), float("nan"), float("inf"), ""  # nonsense is a reason to stop
        self.guard.take_command(time.monotonic(), *values)

    def on_alive(self, x: String) -> None:
        d = m.unpack(x)
        self.guard.take_network(time.monotonic(), d.get("fine") is True, str(d.get("text", "")))

    def on_order(self, x: String) -> None:
        d = m.unpack(x)
        if not d.get("open"):
            self.guard.close()
            return
        if self.guard.order is None or self.guard.order.run != d["run"]:
            points = [(float(x), float(y)) for x, y in d["points"]]
            order = Order(d["run"], points, float(d["half_width"]), float(d["seconds"]))
            self.guard.open(time.monotonic(), order)
            self.get_logger().info(f"drive {order.run} is open, points {points}, {order.half_width} m to both sides")

    def look_around(self) -> None:
        """Does another program send to the robot? Does anybody listen?"""
        me = (self.get_name(), self.get_namespace())
        others = [f"{p.node_namespace.rstrip('/')}/{p.node_name}" for p in self.get_publishers_info_by_topic(self.robot.topic_name)
                  if (p.node_name, p.node_namespace) != me]  # fmt: skip
        others += [f"{n} programs on {t}" for t in (m.PLAN, m.ALIVE) if (n := self.count_publishers(t)) > 1]
        self.guard.take_senders(sorted(set(others)))
        self.listeners = self.robot.get_subscription_count()

    # what goes out

    def send(self, speed: float, turn: float) -> None:
        if self.stamped:
            out = TwistStamped()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = "base_link"
            twist = out.twist
        else:
            out = twist = Twist()
        twist.linear.x, twist.angular.z = float(speed), float(turn)
        self.robot.publish(out)

    def tick(self) -> None:
        now, g = time.monotonic(), self.guard
        answer = g.decide(now)
        self.send(answer.speed, answer.turn)
        changed = answer.passes != self.passes or answer.reason != self.last_state.get("reason", "")
        self.count += 1
        if changed or self.count % 5 == 0:
            state = g.report(now, answer)
            state["listeners"] = self.listeners
            state["detail"] = g.detail(now, answer.reason)
            self.state.publish(m.pack(state))
            if changed:
                self.note(now, state)
            self.last_state = state
        if answer.passes:
            self.before = g.speed
        # the robot moves although it gets zero: somebody drives it with the remote control
        self.moved = self.moved + 1 / self.settings.guard.rate if not answer.passes and abs(g.speed) > 0.1 else 0.0
        if self.moved > 1.0 and self.log.row is not None and not self.log.row["moved_without_us"]:
            self.log.row["moved_without_us"] = "yes"
        self.passes = answer.passes

    def note(self, now: float, state: dict) -> None:
        """Every stop of a drive gets one line, with the reason that came first."""
        moved = self.log.row is not None and bool(self.log.row["moved_without_us"])
        if state["passes"]:
            self.log.end(now, moved)
            self.get_logger().info("driving")
        elif self.passes:
            self.log.begin(now, state, self.before)
            self.get_logger().warning(f"STOP: {state['text']} ({' + '.join(state['reasons'])}) {state['detail']}")

    def finish(self) -> None:
        for _ in range(5):
            self.send(0.0, 0.0)
            time.sleep(0.02)
        self.log.end(time.monotonic())


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # so that the last zeros can still be sent
    node = GuardNode()

    def end(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, end)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
