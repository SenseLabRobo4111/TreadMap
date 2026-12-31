"""Chooses the way and sends speed and turn rate to the guard. The same program for every network.

The eye sends the costs of all ways five times a second. This node adds the goal and the corridor, takes the cheapest
way (planner.py) and drives along it. At the start it drives a few metres straight ahead, because the networks need
their first key images. It never talks to the robot: the guard decides what passes.
"""

from __future__ import annotations

import math
import signal
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from . import messages as m
from .planner import Task, bunker, choose, follow
from .settings import Settings


class Driver:
    """Everything besides ROS. ways() takes a message of the eye, command() gives speed and turn rate."""

    def __init__(self, settings: Settings):
        self.s, self.p = settings, settings.planner
        _, self.rules = bunker(settings)
        self.scale = settings.vehicle.tracks_over_true_way
        self.close()

    def open(self, run: str, points, half_width: float) -> None:
        """points: one goal (ahead, left), or a list of points. The last one is the goal."""
        self.close()
        points = np.array(points, float).reshape(-1, 2)
        self.points = np.r_[np.zeros((1, 2)), points]
        self.length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        route = self.points if len(points) > 1 else None  # one goal: corridor straight ahead, as in the simulation
        self.run, self.at = run, 1
        self.task = Task(points[0], float(half_width), route, len(points) == 1)
        self.state = "waits for the eye"

    def next_point(self, place: np.ndarray) -> None:
        """The next point is taken when the present one is close or has been passed."""
        while not self.task.last:
            here, way = self.points[self.at], self.points[self.at] - self.points[self.at - 1]
            if np.hypot(*(here - place)) > self.p.next_point and (place - here) @ way < 0:
                return
            self.at += 1
            self.task.goal, self.task.last = self.points[self.at], self.at == len(self.points) - 1
            self.nearest = math.inf

    def close(self) -> None:
        self.run, self.task, self.state = "", None, "no drive is open"
        self.points, self.length = np.zeros((2, 2)), np.ones(2)
        self.bend, self.want, self.chosen_at = 0.0, 0.0, -math.inf
        self.row, self.way, self.shown = None, 0.0, {}
        self.turn, self.nearest, self.at, self.reached = 0.0, math.inf, 1, 0.0
        self.image, self.delay = -1, 0.0  # newest image behind the choice, and its age when it came into use

    def ways(self, d: dict, now: float, clock: float = 0.0) -> None:
        """New costs of all ways. clock: time of day, for the delay since the image was taken."""
        if self.task is None or d["run"] != self.run or self.state == "arrived":
            return
        if d["image_number"] != self.image:
            self.image, self.delay = d["image_number"], clock - d.get("image_time", clock)
        p, r = self.p, self.rules
        place, heading = np.array([d["ahead"], d["left"]]), float(d["heading"])
        self.next_point(place)
        far = float(np.hypot(*(self.task.goal - place)))
        done = self.length[self.at] - min(far, self.length[self.at] - self.length[self.at - 1])
        self.reached = max(self.reached, 100 * float(done / self.length[-1]))
        speed = p.speed
        self.nearest = min(self.nearest, far)
        passed = self.task.last and far < p.passed and far > self.nearest + 0.05  # it was close and gets farther away again
        if self.task.last and far < p.arrived or passed:
            self.state, self.bend, self.want, self.chosen_at = "arrived", 0.0, 0.0, now
            return
        if d["way"] < p.run_up:  # straight ahead on the line of the start
            self.state, self.row = "run-up", None
            self.bend = float(np.clip(-2.0 * heading - 1.0 * place[1], -0.3, 0.3))
            free = r.reach
            self.shown = {}
        else:
            self.state = "drives"
            ways, costs = np.array(d["ways"], float), np.array(d["costs"], float)
            lines = follow(d["now"], ways, r)
            c = choose(r, self.task, costs, lines, ways, bool(d["stays"]), place, heading, float(d.get("weight", 0.0)))
            self.bend, free, self.row = c.bend, c.free, [float(v) for v in ways[c.way]]
            self.shown = dict(pick=c.way, free=round(c.free, 2), worst=round(c.worst, 3), price=round(float(c.price[c.way]), 3),
                              line=np.round(c.line[::4], 2), blocked=c.blocked)  # fmt: skip
        if free < p.slow_before:  # the ground ahead looks blocked: slowly, but as in the simulation it goes on
            speed = max(p.slow, p.speed * free / p.slow_before)
        behind = d["way"] - d["image_way"]  # metres driven since the newest finished image
        if d["way"] >= p.run_up and behind > p.wait_from:  # a slow network: slower and slower, then it waits for the next ground
            speed *= max(0.0, (p.wait_way - behind) / (p.wait_way - p.wait_from))
            if speed < 0.05:
                speed, self.state = 0.0, "waits for the network"
        self.want = min(speed, max(p.slow, 0.5 * far)) if self.task.last else speed
        self.way, self.chosen_at = float(d["way"]), now

    def command(self, now: float) -> dict:
        """What goes to the guard, 20 times a second. age: seconds since the way was chosen."""
        want = self.want * self.bend / self.scale
        step = self.p.turn_change / self.p.rate
        self.turn += min(max(want - self.turn, -step), step)
        turn = self.turn if self.want > 0 else 0.0
        return dict(run=self.run, state=self.state, speed=round(self.want, 4), turn=round(turn, 5),
                    age=round(min(now - self.chosen_at, 1e6), 4), row=self.row, way=self.way, point=self.at,
                    points=len(self.points) - 1, reached=round(self.reached, 1), image=self.image,
                    delay=round(self.delay, 3), **self.shown)  # fmt: skip


class PlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("planner")
        self.driver = Driver(Settings())
        self.out = self.create_publisher(String, m.PLAN, m.NEWEST)
        self.create_subscription(String, m.WAYS, self.on_ways, m.NEWEST)
        self.create_subscription(String, m.ORDER, self.on_order, m.KEPT)
        self.create_timer(1 / self.driver.p.rate, self.tell)

    def on_ways(self, x: String) -> None:
        self.driver.ways(m.unpack(x), time.monotonic(), time.time())
        self.tell()

    def on_order(self, x: String) -> None:
        d = m.unpack(x)
        if not d.get("open"):
            self.driver.close()
        elif self.driver.run != d["run"]:
            self.driver.open(d["run"], d["points"], d["half_width"])

    def tell(self) -> None:
        self.out.publish(m.pack(self.driver.command(time.monotonic())))


def main() -> None:
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PlannerNode()

    def end(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, end)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
