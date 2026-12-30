"""Depth maps of the last metres -> one height map around the robot, as in the simulation (planner.py there, step 1).

Every depth map becomes a map of square cells that is fixed to the own path of the robot. A cell takes the middle
height of its points. Things higher over the low ground around them than the camera are left out, so that sky and
branches do not count. The maps of the last metres of way are laid over each other, and a cell takes the middle one of
its heights.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

SOURCE = Path(__file__).with_name("raster.cpp")
NEAREST, FARTHEST = 0.5, 16.0  # depth of the pixels that are used, metres


@dataclass(frozen=True)
class MapSize:
    """Settings of the maps. The numbers of the simulation are in planner.WARTHOG, those of the robot in BUNKER."""

    cell: float  # side of a cell, metres
    cells: int  # rows and columns of the joined map, the robot stands in the middle
    box: tuple[float, float, float, float]  # part of the ground that one image gives: from, to ahead, from, to left
    tall: float  # things higher than this over the ground around them are left out: the height of the camera
    back: float  # metres of way over which maps are joined
    jump: float = 0.12
    between: int = 4


def build() -> ctypes.CDLL | None:
    """The fast version of the raster. None if this computer has no compiler."""
    if os.environ.get("TREADMAP_NO_COMPILER"):
        return None
    text = SOURCE.read_bytes()
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "treadmap_robot"
    library = folder / f"raster_{hashlib.md5(text).hexdigest()[:8]}.so"
    if not library.exists():
        if not shutil.which("g++"):
            return None
        folder.mkdir(parents=True, exist_ok=True)
        part = library.with_suffix(f".{os.getpid()}.part")
        for more in (["-march=native"], []):  # not every compiler knows the processor
            done = subprocess.run(["g++", "-O3", *more, "-shared", "-fPIC", "-o", part, SOURCE], capture_output=True)
            if not done.returncode:
                break
        else:
            return None
        part.replace(library)
    code = ctypes.CDLL(str(library))
    code.points.restype = ctypes.c_long
    return code


CODE = build()
_f, _d = ctypes.POINTER(ctypes.c_float), ctypes.c_double


def points(depth: np.ndarray, lens: np.ndarray, to_level: np.ndarray, size: MapSize) -> np.ndarray:
    """Points of a depth map in level axes, inside the box (n x 3). lens: 3 x 3 for this map. to_level: 4 x 4."""
    depth = np.ascontiguousarray(depth, np.float32)
    if CODE is None:
        return points_numpy(depth, lens, to_level, size)
    k = np.array([lens[0, 0], lens[1, 1], lens[0, 2], lens[1, 2]])
    turn = np.ascontiguousarray(to_level[:3], np.float64)
    out = np.empty((depth.size * size.between, 3), np.float32)
    p = lambda a, kind: a.ctypes.data_as(kind)  # noqa: E731
    n = CODE.points(p(depth, _f), depth.shape[0], depth.shape[1], p(k, ctypes.POINTER(_d)), p(turn, ctypes.POINTER(_d)),
                    _d(NEAREST), _d(FARTHEST), _d(size.jump), size.between, *map(_d, size.box), p(out, _f), len(out))  # fmt: skip
    return out[: max(n, 0)]


def points_numpy(depth: np.ndarray, lens: np.ndarray, to_level: np.ndarray, size: MapSize) -> np.ndarray:
    """The same without a compiler, several times slower."""
    j = 1 + size.jump
    z = np.where(np.isfinite(depth), depth, 0.0).astype(np.float64)
    good = (z > 0.05) & (z < 1e4)

    def apart(a: np.ndarray, b: np.ndarray, known: np.ndarray) -> np.ndarray:
        return known & ((a > b * j) | (b > a * j))

    left, right, above, below = (np.zeros_like(good) for _ in range(4))
    left[:, 1:] = apart(z[:, 1:], z[:, :-1], good[:, :-1])
    right[:, :-1] = apart(z[:, :-1], z[:, 1:], good[:, 1:])
    above[1:] = apart(z[1:], z[:-1], good[:-1])
    below[:-1] = apart(z[:-1], z[1:], good[1:])
    good &= ~((left & right) | (above & below))
    joined = np.zeros_like(good)
    joined[1:] = good[1:] & good[:-1] & ~above[1:]
    v, u = np.mgrid[0 : z.shape[0], 0 : z.shape[1]]
    out = []
    for q in range(size.between):
        t = q / size.between
        use = joined if q else good
        a, row, column = z[use], v[use], u[use]
        if q:
            a = 1 / ((1 - t) / a + t / z[row - 1, column])
        keep = (a >= NEAREST) & (a <= FARTHEST)
        a, row, column = a[keep], row[keep], column[keep]
        ray = np.stack([(column + 0.5 - lens[0, 2]) / lens[0, 0] * a, (row - t + 0.5 - lens[1, 2]) / lens[1, 1] * a, a], 1)
        out.append(ray @ to_level[:3, :3].T + to_level[:3, 3])
    p = np.concatenate(out)
    x0, x1, y0, y1 = size.box
    return p[(p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)].astype(np.float32)


def cells(p: np.ndarray, size: MapSize) -> np.ndarray:
    """Middle height of the points in every cell of a map with the corner 0, 0. nan: no point."""
    n = size.cells
    p = np.ascontiguousarray(p, np.float32)
    if CODE is None:
        return cells_numpy(p, size)
    out = np.empty((n, n), np.float32)
    CODE.cells(p.ctypes.data_as(_f), ctypes.c_long(len(p)), _d(size.cell), n, n, _d(size.tall), out.ctypes.data_as(_f))
    return out


def cells_numpy(p: np.ndarray, size: MapSize) -> np.ndarray:
    n, out = size.cells, np.full(size.cells**2, np.nan, np.float32)
    i = np.floor(p[:, :2].astype(np.float64) / size.cell).astype(int)
    inside = ((i >= 0) & (i < n)).all(1)
    cell, height = i[inside, 0] * n + i[inside, 1], p[inside, 2]
    if not len(cell):
        return out.reshape(n, n)
    order = np.lexsort((height, cell))
    cell, height = cell[order], height[order]
    known, first, count = np.unique(cell, return_index=True, return_counts=True)
    lowest = np.full(n * n, np.inf)
    lowest[known] = height[first + (0.05 * (count - 1)).astype(int)]
    around = minimum_filter(lowest.reshape(n, n), 7, mode="constant", cval=np.inf).ravel()
    low = np.add.reduceat((height <= (around[cell] + size.tall).astype(np.float32)).astype(int), first)
    out[known] = np.where(low > 0, height[first + (np.maximum(low, 1) - 1) // 2], np.nan)
    return out.reshape(n, n)


def level(attitude: np.ndarray) -> np.ndarray:
    """Vehicle axes -> level axes: x along the heading, z against gravity (3 x 3)."""
    up = attitude[2] / np.linalg.norm(attitude[2])
    x = np.array([1.0, 0, 0])
    x = x - (x @ up) * up
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(up, x), up])


@dataclass
class OneMap:
    corner: np.ndarray  # number of the first cell on the grid of the own path
    height: np.ndarray
    way: float  # driven distance at the image
    sinkage: float


class GroundMap:
    """The maps of the last metres. origin_height: from the ground up to the origin of the vehicle axes."""

    def __init__(self, size: MapSize, origin_height: float = 0.0):
        self.size = size
        self.maps: list[OneMap] = []  # never changed, only replaced: another thread may be reading it
        self.raise_ = np.array([0, 0, origin_height])

    def see(self, depth, lens, camera, attitude, place, way: float, sinkage: float) -> None:
        """A new depth map (visible ground, metres).

        camera: 4 x 4, camera axes to vehicle axes. attitude, place: of the vehicle on its own path at the image.
        way: driven distance. sinkage: foretold, metres, 0 if the network says nothing.
        """
        s, m = self.size, level(attitude)
        to_level = np.eye(4)
        to_level[:3, :3], to_level[:3, 3] = m @ camera[:3, :3], m @ (camera[:3, 3] + self.raise_)
        p = points(np.where(np.isfinite(depth), depth, 0), lens, to_level, s)
        foot = place - attitude @ self.raise_
        corner = np.floor(foot[:2] / s.cell).astype(int) - s.cells // 2
        shift = foot - [corner[0] * s.cell, corner[1] * s.cell, 0.0]
        p = p @ (attitude @ m.T).T.astype(np.float32) + shift.astype(np.float32)
        new = OneMap(corner, cells(p, s), way, float(sinkage))
        self.maps = [one for one in self.maps if way - one.way <= s.back] + [new]

    def joined(self, foot: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """The maps laid over each other around the robot: heights (nan: unseen), corner (m), foretold sinkage (m)."""
        s, maps = self.size, self.maps
        n, corner = s.cells, np.floor(foot[:2] / s.cell).astype(int) - s.cells // 2
        if not maps:
            return np.full((n, n), np.nan, np.float32), corner * s.cell, 0.0
        layers = np.full((len(maps), n, n), np.nan, np.float32)
        for layer, one in zip(layers, maps):
            a, b = one.corner - corner
            u0, u1, v0, v1 = max(a, 0), min(a + n, n), max(b, 0), min(b + n, n)
            if u1 > u0 and v1 > v0:
                layer[u0:u1, v0:v1] = one.height[u0 - a : u1 - a, v0 - b : v1 - b]
        count = np.isfinite(layers).sum(0)
        layers.sort(0)
        k = np.maximum(count - 1, 0)
        low, high = (np.take_along_axis(layers, i[None], 0)[0] for i in (k // 2, (k + 1) // 2))
        sinkage = float(np.median([one.sinkage for one in maps[-5:]]))
        return np.where(count > 0, 0.5 * (low + high), np.nan), corner * s.cell, sinkage


def filled(m: np.ndarray) -> np.ndarray:
    """Unseen cells take the lowest of their known neighbours, ring by ring: hidden ground is ground."""
    m = np.where(np.isfinite(m), m, np.inf).astype(np.float32)
    for _ in range(max(m.shape)):
        empty = np.isinf(m)
        if not empty.any():
            break
        m = np.where(empty, minimum_filter(m, 3, mode="constant", cval=np.inf), m)
    return np.where(np.isinf(m), 0, m)


def stands_out(m: np.ndarray, more: float) -> np.ndarray:
    """Seen cells, and their neighbours, that are higher by more than `more` than the mean of the seen ground around."""
    p = np.pad(m, 3, constant_values=np.nan)
    rows, columns = m.shape
    ring = [(3, 0), (-3, 0), (0, 3), (0, -3), (2, 2), (2, -2), (-2, 2), (-2, -2)]
    around = np.stack([p[3 + a : 3 + a + rows, 3 + b : 3 + b + columns] for a, b in ring])
    count = np.isfinite(around).sum(0)
    out = (np.nan_to_num(m - np.nansum(around, 0) / np.maximum(count, 1), nan=0.0) > more) & (count >= 4)
    q = np.pad(out, 1)
    shifts = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return np.logical_or.reduce([q[1 + a : 1 + a + rows, 1 + b : 1 + b + columns] for a, b in shifts])
