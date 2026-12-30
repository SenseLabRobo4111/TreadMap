"""The own path of the robot from its tracks and its inertial unit, message by message.

It is the own motion of the paper (scripts/prepare/shared.py: own_attitude, along_axis), which reads whole recordings
and uses past data only. Here the same steps are made while the data arrive. The robot has to stand still at the start:
the offset of the gyroscope and the direction of gravity come from this stand.
"""

from __future__ import annotations

import bisect
import math

import numpy as np

GRID = 0.02  # seconds between two steps of the way
SPACE = 0.05  # metres between two images that are kept, set by the caller


def turned(attitude: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """Attitude after a small turn (rotation vector in the axes of the vehicle)."""
    angle = math.sqrt(turn[0] * turn[0] + turn[1] * turn[1] + turn[2] * turn[2]) + 1e-12
    x, y, z = turn / angle
    axis = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return attitude @ (np.eye(3) + math.sin(angle) * axis + (1 - math.cos(angle)) * axis @ axis)


def upright(gravity: np.ndarray) -> np.ndarray:
    """Attitude with the smallest turn that puts the measured push against gravity on the z axis."""
    x, y, z = gravity / np.linalg.norm(gravity)
    axis = np.array([[0, 0, -x], [0, 0, -y], [x, y, 0]])  # of the turn from (x, y, z) to (0, 0, 1)
    return np.eye(3) + axis + axis @ axis / (1 + z)


class OwnPath:
    """Attitude and place of the robot. All times are the time stamps of the inertial unit."""

    LONGEST_STAND = 12.0  # seconds that are kept while the robot stands
    SHORTEST_STAND = 1.5

    def __init__(self, unit: np.ndarray, tracks_over_true_way: float):
        """unit: 3 x 3, axes of the inertial unit to vehicle axes."""
        self.unit, self.scale = unit, tracks_over_true_way
        self.rows: list[tuple] = []  # inertial data that are not worked in yet: time, turn rate and push of the unit
        self.wheels_t: list[float] = []
        self.wheels_v: list[float] = []
        self.moving = False
        self.stood = False
        # the course, one entry per inertial reading
        self.times: list[float] = []
        self.attitudes: list[np.ndarray] = []
        self.turns: list[np.ndarray] = []  # turn from the entry before
        self.offset = np.zeros(3)
        self.push_scale = 1.0
        self.last_rate = np.zeros(3)
        # the way, one entry per step of the grid
        self.start: float | None = None
        self.grid_v: np.ndarray | None = None
        self.places: list[np.ndarray] = []
        self.driven: list[float] = []

    # ------------------------------------------------------------------------------------------------------- input

    def add_tracks(self, time: float, speed: float) -> None:
        if self.wheels_t and time <= self.wheels_t[-1]:
            return
        self.wheels_t.append(time)
        self.wheels_v.append(speed)
        self.work()

    def add_inertial(self, time: float, turn: np.ndarray, push: np.ndarray) -> None:
        """turn rate (rad/s) and push (m/s^2) in the axes of the unit."""
        last = self.rows[-1][0] if self.rows else self.times[-1] if self.times else -math.inf
        if time > last and np.isfinite(turn).all() and np.isfinite(push).all():
            self.rows.append((time, np.asarray(turn, float), np.asarray(push, float)))

    # ----------------------------------------------------------------------------------------------------- the stand

    def standing_for(self) -> float:
        """Seconds of data from the stand at the start."""
        return 0.0 if self.moving or len(self.rows) < 2 else self.rows[-1][0] - self.rows[0][0]

    def quiet(self) -> bool:
        """The robot stands and the gyroscope is quiet, so that its offset can be read."""
        if self.moving:
            return self.stood
        if self.standing_for() < self.SHORTEST_STAND:
            return False
        turn = np.array([r[1] for r in self.rows])
        return bool((turn @ self.unit.T).std(0).max() < 0.02)

    def departs(self) -> bool:
        """The tracks turn, or the gyroscope sees a turn over half a second."""
        first = self.rows[0][0]
        speeds = self.wheels_v[bisect.bisect_left(self.wheels_t, first) :]
        if speeds and max(abs(speeds[-1]), abs(speeds[max(-len(speeds), -3)])) > 0.02:
            return True
        half = max(1, bisect.bisect_left([r[0] for r in self.rows[:400]], first + 0.5))
        if len(self.rows) < 3 * half:
            return False
        at_first = np.mean([r[1] for r in self.rows[: 2 * half]], 0)
        return bool(np.abs(np.mean([r[1] for r in self.rows[-half:]], 0) - at_first).max() > 0.01)

    def begin(self) -> None:
        """The robot has started to move: works in everything since the stand, as if it were read at once."""
        self.moving = True
        rows = self.rows
        first = rows[0][0]
        i = bisect.bisect_left(self.wheels_t, first)
        moved = [t for t, v in zip(self.wheels_t[i:], self.wheels_v[i:]) if abs(v) > 0.02]
        departure = min(moved[0] if moved else math.inf, self.first_turn())
        stand = min(max(departure - first - 0.5, self.SHORTEST_STAND), 30.0)
        n = sum(1 for r in rows if r[0] < first + stand)
        turn = np.array([r[1] for r in rows]) @ self.unit.T
        push = np.array([r[2] for r in rows]) @ self.unit.T
        self.push_scale = 9.81 / float(np.median(np.linalg.norm(push, axis=1)))
        self.stood = bool(turn[:n].std(0).max() < 0.02)
        self.offset = turn[:n].mean(0) if self.stood else np.zeros(3)
        self.times, self.turns = [first], [np.zeros(3)]
        self.attitudes, self.last_rate = [upright(push[:n].mean(0))], turn[0]
        self.start = max(first, self.wheels_t[i] if i < len(self.wheels_t) else first) + 0.1
        self.places, self.driven = [np.zeros(3)], [0.0]
        self.rows = rows[1:]

    def first_turn(self) -> float:
        """Time at which the gyroscope sees the first turn, as Recording.departure of the paper."""
        times, turn = np.array([r[0] for r in self.rows]), np.array([r[1] for r in self.rows])
        half = max(1, int((times < times[0] + 0.5).sum()))
        if len(times) <= half:
            return math.inf
        total = np.cumsum(np.r_[np.zeros((1, 3)), turn], 0)
        mean = (total[half:] - total[:-half]) / half
        turns = np.abs(mean - turn[: 2 * half].mean(0)).max(1) > 0.01
        return float(times[half - 1 :][turns][0]) if turns.any() else math.inf

    # -------------------------------------------------------------------------------------------------------- work

    def work(self) -> None:
        """Works in all inertial data up to the last speed of the tracks."""
        if not self.moving:
            if len(self.rows) < 2 or not self.wheels_t:
                return
            if not self.departs():
                oldest = self.rows[-1][0] - self.LONGEST_STAND
                if self.rows[0][0] < oldest - 1.0:
                    self.rows = self.rows[bisect.bisect_left([r[0] for r in self.rows], oldest) :]
                    k = max(bisect.bisect_left(self.wheels_t, self.rows[0][0]) - 1, 0)
                    self.wheels_t, self.wheels_v = self.wheels_t[k:], self.wheels_v[k:]
                return
            self.begin()
        done = 0
        for time, turn, push in self.rows:
            if time > self.wheels_t[-1]:
                break
            self.attitude_step(time, self.unit @ turn, self.unit @ push * self.push_scale)
            done += 1
        self.rows = self.rows[done:]
        self.way_steps()

    def attitude_step(self, time: float, rate: np.ndarray, push: np.ndarray) -> None:
        """One reading of the inertial unit, own_attitude() of the paper."""
        before = self.attitudes[-1]
        step = min(time - self.times[-1], 0.1)
        strength = math.sqrt(push @ push)
        pull = np.zeros(3)
        if abs(strength - 9.81) < 1:
            up, a = before[2], push / strength
            pull = np.array([a[1] * up[2] - a[2] * up[1], a[2] * up[0] - a[0] * up[2], a[0] * up[1] - a[1] * up[0]])
            pull = pull - up * (up @ pull)
        gain = 0.02 if time - self.times[0] > 8 else 0.3
        turn = (0.5 * (rate + self.last_rate) - self.offset + gain * pull) * step
        self.last_rate = rate
        self.times.append(time)
        self.turns.append(turn)
        self.attitudes.append(turned(before, turn))

    def way_steps(self) -> None:
        """The way along the long axis of the robot with the speed of the tracks, along_axis() of the paper."""
        end = min(self.times[-1], self.wheels_t[-1])
        n = int((end - self.start) / GRID) + 1
        if self.grid_v is None:
            if n < 1:
                return
            self.grid_v = self.velocity(self.start)
        for i in range(len(self.places), n):
            v = self.velocity(self.start + i * GRID)
            step = GRID / 2 * (v + self.grid_v)
            self.places.append(self.places[-1] + step)
            self.driven.append(self.driven[-1] + math.sqrt(step @ step))
            self.grid_v = v

    def velocity(self, time: float) -> np.ndarray:
        i = min(max(bisect.bisect_left(self.wheels_t, time), 1), len(self.wheels_t) - 1)
        if len(self.wheels_t) == 1:
            speed = self.wheels_v[0]
        else:
            a, b = self.wheels_t[i - 1], self.wheels_t[i]
            share = min(max((time - a) / (b - a), 0.0), 1.0)
            speed = self.wheels_v[i - 1] * (1 - share) + self.wheels_v[i] * share
        return self.attitude(time)[:, 0] * (speed / self.scale)

    # ------------------------------------------------------------------------------------------------------ output

    @property
    def known_until(self) -> float:
        """Up to this time attitude and place are known."""
        if not self.moving:
            return min(self.rows[-1][0], self.wheels_t[-1]) if self.rows and self.wheels_t else -math.inf
        return self.start + (len(self.places) - 1) * GRID

    def attitude(self, time: float) -> np.ndarray:
        """Vehicle axes to fixed axes with z up (3 x 3)."""
        if not self.moving:
            push = np.mean([r[2] for r in self.rows[-200:]], 0) @ self.unit.T
            return upright(push)
        i = bisect.bisect_left(self.times, time)
        if i == 0:
            return self.attitudes[0]
        if i == len(self.times):
            return self.attitudes[-1]
        share = (time - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        return turned(self.attitudes[i - 1], self.turns[i] * share)

    def place(self, time: float) -> np.ndarray:
        """Metres from the start."""
        return self.between(self.places, time) if self.moving else np.zeros(3)

    def way(self, time: float) -> float:
        """Driven metres since the start."""
        return float(self.between(self.driven, time)) if self.moving else 0.0

    def between(self, values: list, time: float):
        a = (time - self.start) / GRID
        if a <= 0:
            return values[0]
        if a >= len(values) - 1:
            return values[-1]
        i = int(a)
        return values[i] * (1 - (a - i)) + values[i + 1] * (a - i)

    @property
    def turn_rate(self) -> float:
        """Yaw rate about the vertical, mean over the last 0.3 s, rad/s."""
        if len(self.times) < 60:
            return 0.0
        up = self.attitudes[-1][2]
        return float(np.sum(self.turns[-60:], 0) @ up / (self.times[-1] - self.times[-61])) if len(self.times) > 60 else 0.0

    @property
    def speed(self) -> float:
        """Speed over the ground if nothing slips, m/s."""
        return self.wheels_v[-1] / self.scale if self.wheels_v else 0.0
