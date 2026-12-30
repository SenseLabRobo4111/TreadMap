"""The guard: may this command go to the robot? The answer is no, unless everything is right.

This file knows neither ROS nor the networks nor the planner, so that every rule can be tested alone. guard_node.py
feeds it and is the only program that sends commands to the robot.

A command passes only while all of this is true:
    a drive is open, and nobody has pressed the emergency button
    a person holds the dead-man button, and has let go of it after the last stop
    the network lives, the planner sends commands, and its choice of the way is younger than one second
    inertial unit, tracks and lidar send data
    the tilt is below its limit, the robot is not too fast
    the robot is inside the corridor and inside the time of the drive
    the lidar sees nothing solid close in front, on the way that the command would drive
    no other program sends commands to the robot
All times are given by the caller in seconds of one clock that never jumps.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .settings import Settings

REASONS = {  # short name: what the person reads. The first one that is true is shown
    "emergency": "emergency button was pressed",
    "no drive": "no drive is open",
    "two senders": "another program sends commands to the robot",
    "button": "the dead-man button is not held",
    "button again": "let go of the button, look, and press it again",
    "imu silent": "no data from the inertial unit",
    "tracks silent": "no speed from the tracks",
    "lidar silent": "no data from the lidar",
    "lidar blind": "the lidar sees almost nothing",
    "tilt": "the robot is tilted too much",
    "too fast": "the robot is faster than allowed",
    "corridor": "the robot has left its corridor",
    "time": "the time of the drive is over",
    "solid ahead": "something solid is close in front",
    "network": "the network does not answer",
    "planner silent": "the planner sends nothing",
    "plan old": "the last choice of the way is too old",
    "bad command": "the command is not allowed",
}


@dataclass
class Answer:
    """What goes to the robot now."""

    speed: float  # m/s
    turn: float  # rad/s
    passes: bool
    reason: str  # short name of the first reason to stop, empty if the command passes
    reasons: list[str] = field(default_factory=list)  # all of them

    @property
    def text(self) -> str:
        return REASONS.get(self.reason, "driving" if self.passes else self.reason)


@dataclass
class Order:
    """One drive as the run manager has opened it."""

    run: str
    points: list[tuple[float, float]]  # metres ahead and to the left of the start, the last one is the goal
    half_width: float  # of the corridor around the line straight ahead (one point) or along the points (several)
    seconds: float  # longest time from the first motion on
    opened: float = 0.0


    def inside(self, ahead: float, left: float, back: float, beyond: float) -> bool:
        """Is this place in the corridor?"""
        if len(self.points) == 1:
            return -back <= ahead <= self.points[0][0] + beyond and abs(left) <= self.half_width
        x0, y0 = 0.0, 0.0
        for x1, y1 in self.points:
            length = math.hypot(x1 - x0, y1 - y0)
            ux, uy = ((x1 - x0) / length, (y1 - y0) / length) if length > 0 else (1.0, 0.0)
            along = min(max((ahead - x0) * ux + (left - y0) * uy, 0.0), length)
            if math.hypot(ahead - x0 - along * ux, left - y0 - along * uy) <= self.half_width:
                return True
            x0, y0 = x1, y1
        return False


class Tilt:
    """Roll, pitch and yaw from the inertial unit alone: gyroscope, pulled slowly to gravity."""

    PULL = 0.5  # per second
    STILL = 0.02  # rad/s, spread of the gyroscope while the robot stands

    def __init__(self) -> None:
        self.up: np.ndarray | None = None  # direction of the sky in vehicle axes
        self.yaw = 0.0
        self.offset = np.zeros(3)
        self.time: float | None = None
        self.last: deque = deque(maxlen=200)

    def add(self, time: float, turn: np.ndarray, push: np.ndarray, stands: bool) -> None:
        """time: stamp of the message. turn (rad/s), push (m/s^2): vehicle axes. stands: the tracks say zero."""
        strength = float(np.linalg.norm(push))
        if not (np.isfinite(turn).all() and 3.0 < strength < 30.0):
            return
        if self.up is None:
            self.up, self.time = push / strength, time
            return
        step = time - self.time
        self.time = time
        if not 0 < step < 0.5:
            return
        self.last.append(turn)
        if stands and len(self.last) == self.last.maxlen:
            rows = np.array(self.last)
            if rows.std(0).max() < self.STILL:
                self.offset = rows.mean(0)
        elif not stands:
            self.last.clear()
        rate = turn - self.offset
        up = self.up - np.cross(rate, self.up) * step
        if abs(strength - 9.81) < 2.0:
            up = up + self.PULL * step * (push / strength - up)
        self.up = up / np.linalg.norm(up)
        self.yaw += float(rate @ self.up) * step

    @property
    def degrees(self) -> float:
        """Angle between the axis of the robot and gravity."""
        return 180.0 if self.up is None else math.degrees(math.acos(max(-1.0, min(1.0, float(self.up[2])))))

    @property
    def roll_pitch(self) -> tuple[float, float]:
        """Degrees. Roll: left side up. Pitch: nose up."""
        if self.up is None:
            return 0.0, 0.0
        x, y, z = self.up
        return math.degrees(math.atan2(y, z)), math.degrees(math.atan2(x, math.hypot(y, z)))


def solid_ahead(points: np.ndarray, settings: Settings, bend: float = 0.0) -> tuple[float, int]:
    """Distance from the front of the robot to the nearest solid thing in its way, and the number of points there.

    points: one scan in lidar axes (n x 3). bend: curvature of the commanded way (1/m, left is positive). The distance
    is infinite if the way is free up to the limit. Solid is a patch of 10 x 10 cm from which most beams come back.
    Grass and dry stalks let more beams through.
    """
    g, v = settings.guard, settings.vehicle
    near = (np.abs(points[:, 0]) < 3.0) & (np.abs(points[:, 1]) < 3.0) & (np.abs(points[:, 2]) < 2.0)
    own = points[near]
    seen = own @ settings.lidar[:3, :3].T + settings.lidar[:3, 3]
    x, y, z = seen.T
    if abs(bend) > 1e-3:  # along and across the arc
        radius, side = 1.0 / bend, math.copysign(1.0, bend)
        across = radius - side * np.hypot(x, y - radius)
        along = np.arctan2(x, (radius - y) * side) / abs(bend)
    else:
        along, across = x, y
    front = v.front + 0.02
    zone = (along > front) & (along < v.front + g.solid_distance) & (np.abs(across) < v.half_width + g.solid_side)
    zone &= (z > g.solid_low) & (z < v.top)
    count = int(zone.sum())
    if count < 10:
        return math.inf, count
    own, along = own[zone], along[zone]
    distance = np.linalg.norm(own, axis=1)
    side = np.degrees(np.arctan2(own[:, 1], own[:, 0]))
    height = np.degrees(np.arcsin(own[:, 2] / distance))
    middle = np.median(side)
    side = (side - middle + 180.0) % 360.0 - 180.0  # no jump at 180 degrees
    column = np.round((side - side.min()) / 0.2).astype(int)  # the lidar has a beam every 0.18 degrees
    row = np.round(height).astype(int)
    row = row - row.min()
    image = np.zeros((row.max() + 1, column.max() + 1))
    image[row, column] = 1
    size = math.degrees(g.solid_patch / float(np.median(distance)))
    wide, high = max(2, round(size / 0.2)), max(2, round(size))
    image = np.pad(image, ((high, high), (wide, wide)))
    total = np.pad(image.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    filled = total[high:, wide:] - total[:-high, wide:] - total[high:, :-wide] + total[:-high, :-wide]
    if filled.max() < g.solid_share * wide * high:
        return math.inf, count
    return float(np.percentile(along, 5) - v.front), count


class Guard:
    """Takes everything that arrives, and answers what goes to the robot."""

    def __init__(self, settings: Settings):
        self.s, self.g = settings, settings.guard
        self.tilt = Tilt()
        self.order: Order | None = None
        self.emergency = False
        self.let_go = False  # the button was seen free since the last stop
        self.held, self.held_at = False, -math.inf
        self.command: tuple[float, float, float, str] = (0.0, 0.0, math.inf, "")  # speed, turn, age of the plan, drive
        self.command_at = self.network_at = -math.inf
        self.network_fine, self.network_text = False, ""
        self.imu_at = self.tracks_at = self.lidar_at = -math.inf
        self.stamps = dict(imu=-math.inf, tracks=-math.inf, lidar=-math.inf)
        self.speed = 0.0  # of the tracks
        self.scan: np.ndarray | None = None
        self.scan_points = 0
        self.solid, self.solid_points = math.inf, 0
        self.senders: list[str] = []
        self.place = np.zeros(2)  # since the start of the drive, by tracks and gyroscope
        self.yaw_start = 0.0
        self.moved_at: float | None = None  # first command that passed
        self.out = 0.0  # speed that was sent last
        self.last: float | None = None

    # ------------------------------------------------------------------------------------------------ what arrives

    def fresh(self, name: str, stamp: float) -> bool:
        """False if a sensor sends the same reading again and again."""
        if stamp <= self.stamps[name]:
            if self.stamps[name] - stamp < 5.0:  # a clock that was set back starts anew
                return False
        self.stamps[name] = stamp
        return True

    def take_button(self, now: float, held: bool) -> None:
        self.held, self.held_at = bool(held), now
        if not held:
            self.let_go = True

    def take_emergency(self) -> None:
        self.emergency = True

    def take_command(self, now: float, speed: float, turn: float, plan_age: float, run: str) -> None:
        """plan_age: seconds since the planner has chosen this way."""
        self.command, self.command_at = (float(speed), float(turn), float(plan_age), run), now

    def take_network(self, now: float, fine: bool, text: str = "") -> None:
        self.network_at, self.network_fine, self.network_text = now, bool(fine), text

    def take_imu(self, now: float, stamp: float, turn: np.ndarray, push: np.ndarray) -> None:
        """turn, push: in the axes of the unit."""
        if self.fresh("imu", stamp):
            self.imu_at = now
            self.tilt.add(stamp, self.s.imu @ turn, self.s.imu @ push, abs(self.speed) < 0.01)

    def take_tracks(self, now: float, stamp: float, speed: float) -> None:
        before = self.stamps["tracks"]
        if not (math.isfinite(speed) and self.fresh("tracks", stamp)):
            return
        self.tracks_at, step = now, stamp - before
        if 0 < step < 0.5:
            pitch = math.radians(self.tilt.roll_pitch[1])
            way = 0.5 * (speed + self.speed) * step / self.s.vehicle.tracks_over_true_way * math.cos(pitch)
            heading = self.heading
            self.place += way * np.array([math.cos(heading), math.sin(heading)])
        self.speed = speed

    def take_lidar(self, now: float, stamp: float, points: np.ndarray) -> None:
        """points: n x 3, lidar axes."""
        if self.fresh("lidar", stamp):
            self.lidar_at, self.scan, self.scan_points = now, points, len(points)
            self.solid, self.solid_points = solid_ahead(points, self.s, self.bend)

    def take_senders(self, names: list[str]) -> None:
        """Other programs that send to the topic of the robot."""
        self.senders = list(names)

    def open(self, now: float, order: Order) -> None:
        """A new drive. The place of the robot becomes the start."""
        order.opened = now
        self.order, self.emergency, self.let_go = order, False, False
        self.place, self.yaw_start, self.moved_at = np.zeros(2), self.tilt.yaw, None
        self.command = (0.0, 0.0, math.inf, "")

    def close(self) -> None:
        self.order = None

    # ------------------------------------------------------------------------------------------------- what is true

    @property
    def heading(self) -> float:
        """Radians to the left of the heading at the start."""
        return self.tilt.yaw - self.yaw_start

    @property
    def bend(self) -> float:
        """Curvature of the way that the last command asks for."""
        speed, turn = self.command[:2]
        return max(-1.0, min(1.0, turn / speed)) if speed > 0.05 and math.isfinite(turn) else 0.0

    def reasons(self, now: float) -> list[str]:
        """Everything that forbids a command now, the most important first."""
        g, out = self.g, []

        def add(name: str, wrong: bool) -> None:
            if wrong:
                out.append(name)

        held = self.held and now - self.held_at <= g.button_silent
        if not held:
            self.let_go = True
        add("emergency", self.emergency)
        add("no drive", self.order is None)
        add("two senders", bool(self.senders))
        add("button", not held)
        add("imu silent", now - self.imu_at > g.imu_silent)
        add("tracks silent", now - self.tracks_at > g.tracks_silent)
        lidar = now - self.lidar_at <= g.lidar_silent
        add("lidar silent", not lidar)
        add("lidar blind", lidar and self.scan_points < g.fewest_points)
        add("tilt", self.tilt.up is not None and not self.tilt.degrees <= g.tilt)
        add("too fast", abs(self.speed) > g.too_fast)
        if self.order is not None:
            add("corridor", not self.order.inside(*map(float, self.place), g.back, g.beyond_goal))
            add("time", self.moved_at is not None and now - self.moved_at > self.order.seconds)
        add("solid ahead", self.solid < g.solid_distance)
        add("network", not self.network_fine or now - self.network_at > g.network_silent)
        speed, turn, age, run = self.command
        silent = now - self.command_at
        add("planner silent", silent > g.command_silent or self.order is not None and run != self.order.run)
        add("plan old", not age + max(silent, 0.0) <= g.plan_age)
        allowed = math.isfinite(speed) and math.isfinite(turn) and -1e-6 <= speed <= 1.02 * g.largest_speed
        add("bad command", not (allowed and abs(turn) <= 1.02 * g.largest_turn))
        return out

    def decide(self, now: float) -> Answer:
        """Called at a fixed rate. The robot gets zero unless there is no reason against the command."""
        step = 0.0 if self.last is None else min(max(now - self.last, 0.0), 0.1)
        self.last = now
        out = self.reasons(now)
        if not out and not self.let_go:
            out = ["button again"]
        if out:
            if out[0] != "button":
                self.let_go = False  # after every stop the person has to let go and press again
            self.out = 0.0
            return Answer(0.0, 0.0, False, out[0], out)
        if self.moved_at is None:
            self.moved_at = now
        speed, turn = self.command[:2]
        speed = min(max(speed, 0.0), self.g.largest_speed)
        self.out = min(speed, self.out + self.g.speed_up * step)
        share = self.out / speed if speed > 1e-6 else 0.0  # the same curve while it speeds up
        return Answer(self.out, turn * share, True, "")

    def detail(self, now: float, reason: str) -> str:
        """The number behind a reason, for the log."""
        def silent(at: float) -> str:
            return f"silent for {now - at:.2f} s"

        age = self.command[2] + now - self.command_at
        return {
            "network": self.network_text if now - self.network_at <= self.g.network_silent else silent(self.network_at),
            "planner silent": silent(self.command_at),
            "plan old": f"{age:.2f} s old",
            "imu silent": silent(self.imu_at),
            "tracks silent": silent(self.tracks_at),
            "lidar silent": silent(self.lidar_at),
            "lidar blind": f"{self.scan_points} points",
            "tilt": f"{self.tilt.degrees:.0f} degrees",
            "solid ahead": f"{self.solid:.2f} m in front, {self.solid_points} points",
            "corridor": f"{self.place[0]:.1f} m ahead, {self.place[1]:+.1f} m left",
            "too fast": f"{self.speed:.2f} m/s",
            "bad command": f"speed {self.command[0]}, turn {self.command[1]}",
            "two senders": ", ".join(self.senders),
        }.get(reason, "")

    def report(self, now: float, answer: Answer) -> dict:
        """What the other programs and the log see."""
        roll, pitch = self.tilt.roll_pitch
        order, left = self.order, None
        if order is not None:
            left = order.seconds - (now - self.moved_at if self.moved_at is not None else 0.0)
        return dict(
            run=order.run if order else "",
            passes=answer.passes,
            reason=answer.reason,
            text=answer.text,
            reasons=answer.reasons,
            speed=round(answer.speed, 3),
            turn=round(answer.turn, 3),
            tracks=round(self.speed, 3),
            ahead=round(float(self.place[0]), 2),
            left=round(float(self.place[1]), 2),
            heading=round(math.degrees(self.heading), 1),
            roll=round(roll, 1),
            pitch=round(pitch, 1),
            solid=None if math.isinf(self.solid) else round(self.solid, 2),
            solid_points=self.solid_points,
            time_left=None if left is None else round(left, 1),
            network=self.network_text,
            others=self.senders,
        )
