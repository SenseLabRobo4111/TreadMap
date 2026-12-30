"""A made-up course for the simulated robot: soft relief, stones and trunks, and a robot that follows its commands.

It tests the programs, not the networks. Nothing here says how the real robot will drive on real ground.
Axes: the robot starts at 0, 0 and looks along x, the goal lies ahead.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
from collections import deque
from pathlib import Path

import numpy as np

from .settings import Settings

CELL, X, Y = 0.025, (-6.0, 32.0), (-9.0, 9.0)


def caster() -> ctypes.CDLL:
    source = Path(__file__).with_name("simcast.cpp")
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "treadmap_robot"
    library = folder / f"simcast_{hashlib.md5(source.read_bytes()).hexdigest()[:8]}.so"
    if not library.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = library.with_suffix(f".{os.getpid()}.part")
        subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-o", part, source], check=True)
        part.replace(library)
    return ctypes.CDLL(str(library))


class World:
    """One course for every number."""

    def __init__(self, seed: int, stones: int = 14, trunks: int = 4, goal: float = 20.0, half_width: float = 3.0, route=()):
        """route: points of a winding route. Then something stands in the middle of every direct way between two points."""
        r = np.random.default_rng(1000 + seed)
        self.seed, self.half_width = seed, half_width
        self.goal = np.array([goal, float(r.choice([-1, 1]) * r.uniform(1.0, 2.0))])
        self.route = np.array([[0.0, 0.0], *route]) if len(route) else None
        if len(route):
            self.goal = self.route[-1].copy()
        x = np.arange(X[0], X[1], CELL) + CELL / 2
        y = np.arange(Y[0], Y[1], CELL) + CELL / 2
        gx, gy = np.meshgrid(x, y, indexing="ij")
        ground = np.zeros_like(gx)
        for length, size in ((14.0, 0.10), (7.0, 0.06), (3.0, 0.015), (1.2, 0.006), (0.5, 0.003)):
            for _ in range(3):
                a, p = r.uniform(0, 2 * np.pi, 2)
                k = 2 * np.pi / (length * r.uniform(0.8, 1.2))
                ground += size * np.sin(k * (np.cos(a) * gx + np.sin(a) * gy) + p)
        start = np.exp(-(gx**2 + gy**2) / 8)  # level ground at the start
        self.ground = (ground * (1 - start)).astype(np.float32)
        self.things = []  # x, y, radius, height, trunk or stone
        for a, b in zip(self.route[1:-1], self.route[2:]) if len(route) else ():
            middle = (a + b) / 2
            self.things.append((float(middle[0]), float(middle[1]), 0.35, 0.6, len(self.things) % 2 == 0))
        blocked, tries = len(self.things), 0
        while len(self.things) < blocked + stones + trunks and tries < 5000:
            tries += 1
            trunk = len(self.things) < blocked + trunks
            if len(route):  # beside the route
                k = r.integers(1, len(self.route) - 1)
                px, py = self.route[k] + r.uniform(0, 1) * (self.route[k + 1] - self.route[k]) + r.uniform(-half_width, half_width, 2)
                if px < 5.5 or min(np.hypot(*(self.route[1:] - [px, py]).T)) < 1.0:
                    continue
            else:
                px, py = r.uniform(5.5, goal - 0.5), r.uniform(-half_width - 0.2, half_width + 0.2)
            radius = r.uniform(0.07, 0.15) if trunk else r.uniform(0.12, 0.30)
            height = 2.0 if trunk else r.uniform(0.05, 0.50)
            near = min([math.hypot(px - q[0], py - q[1]) - q[2] - radius for q in self.things], default=9)
            if math.hypot(px - self.goal[0], py - self.goal[1]) < 1.6 or near < 0.35:
                continue
            self.things.append((px, py, radius, height, trunk))
        self.surface = self.ground.copy()
        for px, py, radius, height, trunk in self.things:
            d = np.hypot(gx - px, gy - py) / radius
            top = height if trunk else height * np.sqrt(np.clip(1 - d**2, 0, None)) ** 0.7
            foot = self.height_at(self.ground, px, py)
            self.surface = np.where(d < 1, np.maximum(self.surface, foot + top), self.surface).astype(np.float32)
        self.code = caster()

    def aside(self, x: float, y: float) -> float:
        """Distance from the middle of the corridor."""
        from .planner import beside_route

        return abs(y) if self.route is None else float(beside_route(self.route, np.array(x), np.array(y)))

    @staticmethod
    def height_at(field: np.ndarray, x, y):
        a = np.clip((np.asarray(x) - X[0]) / CELL - 0.5, 0, field.shape[0] - 1.001)
        b = np.clip((np.asarray(y) - Y[0]) / CELL - 0.5, 0, field.shape[1] - 1.001)
        i, j = a.astype(int), b.astype(int)
        u, v = a - i, b - j
        return (field[i, j] * (1 - u) * (1 - v) + field[i + 1, j] * u * (1 - v) + field[i, j + 1] * (1 - u) * v
                + field[i + 1, j + 1] * u * v)  # fmt: skip

    def cast(self, start: np.ndarray, rays: np.ndarray, far: float) -> np.ndarray:
        """Distance along every ray (n x 3, length one), 0 if it hits nothing."""
        rays = np.ascontiguousarray(rays, np.float32)
        out = np.empty(len(rays), np.float32)
        f, d = ctypes.POINTER(ctypes.c_float), ctypes.c_double
        start = np.ascontiguousarray(start, np.float64)
        self.code.cast(self.surface.ctypes.data_as(f), *self.surface.shape, d(CELL), d(X[0]), d(Y[0]),
                       start.ctypes.data_as(ctypes.POINTER(d)), rays.ctypes.data_as(f), ctypes.c_long(len(rays)), d(far),
                       out.ctypes.data_as(f))  # fmt: skip
        return out

    def depth(self, camera: np.ndarray, lens: np.ndarray, coarse: int = 2) -> np.ndarray:
        """True depth map of 320 x 512 pixels. camera: 4 x 4 in the world."""
        v, u = np.mgrid[0 : 320 // coarse, 0 : 512 // coarse]
        x, y = (u + 0.5) * coarse, (v + 0.5) * coarse
        rays = np.stack([(x - lens[0, 2]) / lens[0, 0], (y - lens[1, 2]) / lens[1, 1], np.ones(u.shape)], -1).reshape(-1, 3)
        length = np.linalg.norm(rays, axis=1)
        way = self.cast(camera[:3, 3], (rays / length[:, None]) @ camera[:3, :3].T, 25.0)
        return np.repeat(np.repeat((way / length).reshape(u.shape), coarse, 0), coarse, 1)


class Robot:
    """Follows speed and turn rate with the delay that the recordings of the real robot show."""

    DELAY, LAG = 0.15, 0.12  # seconds, fitted to the four recordings

    def __init__(self, world: World, settings: Settings, slip: float = 0.0):
        self.world, self.v = world, settings.vehicle
        self.x = self.y = self.yaw = 0.0
        self.speed = self.turn = 0.0  # over the ground
        self.slip, self.time = slip, 0.0
        self.waiting: deque = deque()
        self.want = (0.0, 0.0)
        self.path: list[tuple] = []
        self.hits: list[str] = []
        self.largest_tilt = 0.0
        self.rest()

    def command(self, speed: float, turn: float) -> None:
        self.waiting.append((self.time + self.DELAY, speed, turn))

    def step(self, dt: float) -> None:
        self.time += dt
        while self.waiting and self.waiting[0][0] <= self.time:
            _, *self.want = self.waiting.popleft()
        k = 1 - math.exp(-dt / self.LAG)
        self.speed += (self.want[0] / self.v.tracks_over_true_way - self.speed) * k
        self.turn += (self.want[1] - self.turn) * k
        way = self.speed * (1 - self.slip) * dt
        middle = self.yaw + self.turn * dt / 2
        self.x, self.y, self.yaw = self.x + way * math.cos(middle), self.y + way * math.sin(middle), self.yaw + self.turn * dt
        self.rest()

    def rest(self) -> None:
        """Stands on the plane through its four contacts."""
        v, end = self.v, self.v.contact_length / 2
        f = np.array([[end, v.half_track], [end, -v.half_track], [-end, v.half_track], [-end, -v.half_track]])
        turn = np.array([[math.cos(self.yaw), -math.sin(self.yaw)], [math.sin(self.yaw), math.cos(self.yaw)]])
        g = f @ turn.T + [self.x, self.y]
        z = self.world.height_at(self.world.surface, g[:, 0], g[:, 1])
        px, py = (z[0] + z[1] - z[2] - z[3]) / 2 / (2 * end), (z[0] + z[2] - z[1] - z[3]) / 2 / (2 * v.half_track)
        n = np.array([-px, -py, 1.0]) / math.sqrt(px * px + py * py + 1)
        ahead = np.array([1.0, 0, px]) / math.sqrt(1 + px * px)
        local = np.stack([ahead, np.cross(n, ahead), n], 1)
        flat = np.eye(3)
        flat[:2, :2] = turn
        self.attitude, self.place = flat @ local, np.array([self.x, self.y, float(z.mean())])
        self.largest_tilt = max(self.largest_tilt, math.degrees(math.acos(min(1.0, float(self.attitude[2, 2])))))

    def hit(self) -> str:
        """What the robot touches: a trunk, or a stone with its belly or its front."""
        v = self.v
        gx, gy = np.meshgrid(np.arange(-v.rear, v.front + 0.01, 0.05), np.linspace(-v.half_width, v.half_width, 13))
        p = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
        q = p @ self.attitude.T + self.place
        above = self.world.height_at(self.world.surface, q[:, 0], q[:, 1]) - q[:, 2]
        belly = np.abs(p[:, 1]) < v.half_track - v.track_width / 2
        if above.max() > 0.8:
            return "hit a trunk"
        if above[belly].max() > v.clearance + 0.02:
            return "a stone touches the belly"
        if above[~belly].max() > v.step + 0.05:
            return "a track meets a high stone"
        return ""

    def pose(self) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = self.attitude, self.place
        return out
