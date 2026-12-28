"""Direction of travel from the images.

The wheels know how far the vehicle goes, and the inertial unit knows how it turns. The camera sees where it goes. A
point that is seen in two images lies on two rays, and these rays and the motion between the images lie in one plane.
So every matched point gives one linear equation for the two angles of the direction of travel. They are solved for
pairs of images about 1 m apart, and a small filter over the driven distance joins the pairs. Only earlier images are
used for the direction at an image.

Directions are given in vehicle axes, as degrees up and left of the x axis. The solver works with the tangents of the
two angles, first left, then up.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import repeat

import cv2
import numpy as np

from .drive import Drive

RAD = np.pi / 180


@dataclass
class ImagePair:
    """The same points in two images, as rays of length one in camera axes (x right, y down, z forward)."""

    first: int  # number of the earlier image
    second: int  # number of the later image
    rays_first: np.ndarray  # m x 3
    rays_second: np.ndarray  # m x 3


class PairFinder:
    """Picks pairs of images that are about 1 m apart while the vehicle drives.

    One image is kept every 0.33 m. It is paired with the first kept image that is 0.95 m further on or more.
    """

    STEP, NEAREST, FARTHEST = 0.33, 0.95, 1.6  # metres

    def __init__(self) -> None:
        self.waiting: list[tuple[int, float]] = []  # kept images without a partner, with their distance

    def add(self, i: int, distance: float) -> list[int]:
        """Takes image i at the driven distance (m). Returns the earlier images that it makes a pair with."""
        if self.waiting and distance - self.waiting[-1][1] < self.STEP:
            return []
        reached = [kept for kept in self.waiting if distance >= kept[1] + self.NEAREST]
        self.waiting = self.waiting[len(reached) :] + [(i, distance)]
        return [first for first, start in reached if distance - start < self.FARTHEST]


def find_points(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Points that can be found again in other images: x and y in pixels (m x 2) and their descriptions (m x 128)."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    grey = cv2.createCLAHE(3.0, (8, 5)).apply(grey)  # evens out the contrast
    points, descriptions = cv2.SIFT_create(900, contrastThreshold=0.012, edgeThreshold=14).detectAndCompute(grey, None)
    return np.array([point.pt for point in points], np.float32).reshape(-1, 2), descriptions


def viewing_rays(points: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Rays of length one in camera axes through points in pixels (m x 2)."""
    x = (points[:, 0] - lens[0, 2]) / lens[0, 0]
    y = (points[:, 1] - lens[1, 2]) / lens[1, 1]
    rays = np.stack([x, y, np.ones(len(points))], 1)
    return rays / np.linalg.norm(rays, axis=1)[:, None]


def match_points(first: tuple, second: tuple, lens: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Rays of the points that two images have in common. first, second: results of find_points(). None: too few."""
    (points_first, known_first), (points_second, known_second) = first, second
    if min(len(points_first), len(points_second)) < 8:
        return None
    best_two = cv2.BFMatcher().knnMatch(known_first, known_second, k=2)
    good = [m[0] for m in best_two if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 8:
        return None
    at_first, at_second = [m.queryIdx for m in good], [m.trainIdx for m in good]
    return viewing_rays(points_first[at_first], lens), viewing_rays(points_second[at_second], lens)


def match_drive(drive: Drive, workers: int = 8) -> list[ImagePair]:
    """Matched points of all pairs of images of a drive, in the order in which a vehicle would find them."""
    finder = PairFinder()
    pairs = [(first, second) for second in range(len(drive)) for first in finder.add(second, drive.distance[second])]
    out, points = [], {}
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(pairs), 100):  # a hundred pairs at a time, so that the memory does not grow
            part = pairs[start : start + 100]
            images = sorted({i for pair in part for i in pair})
            new = [i for i in images if i not in points]
            points = {i: points[i] for i in images if i in points}
            points.update(zip(new, pool.map(lambda i: find_points(drive.image(i)), new)))
            first, second = [points[i] for i, _ in part], [points[i] for _, i in part]
            rays = pool.map(match_points, first, second, repeat(drive.lens))
            out += [ImagePair(*pair, *both) for pair, both in zip(part, rays) if both is not None]
    return out


def pairs_by_end(pairs: list[ImagePair]) -> dict[int, list[ImagePair]]:
    """Pairs that end with each image, so that a loop over the images meets them when they become known."""
    out: dict[int, list[ImagePair]] = {}
    for pair in pairs:
        out.setdefault(pair.second, []).append(pair)
    return out


def pair_equations(
    pair: ImagePair, first: np.ndarray, second: np.ndarray, camera: np.ndarray, driven: float
) -> np.ndarray:
    """One equation e0 + e1 left + e2 up + e3 = 0 for every matched point (m x 4), in the tangents of both angles.

    first, second: attitudes at both images. camera: 4 x 4, camera axes to vehicle axes. driven: metres between them.
    """
    rotation, place = camera[:3, :3], camera[:3, 3]
    a = pair.rays_first @ (first @ rotation).T
    b = pair.rays_second @ (second @ rotation).T
    normal = np.cross(a, b)
    mean = 0.5 * (first + second)
    equations = np.c_[normal @ mean * driven, normal @ ((second - first) @ place)]
    moved = np.linalg.norm(normal, axis=1) > 0.004  # a point that hardly moves in the image says nothing
    return equations[moved].astype(np.float32)


def solve_pair(equations: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direction of travel (tangents left, up) that fits the equations of one pair, and its 2 x 2 covariance.

    Wrong matches lose their weight. The noise is estimated from the matches themselves.
    """
    matrix = equations[:, 1:3].astype(float)
    right = -(equations[:, 0] + equations[:, 3]).astype(float)
    x = np.array(start, float)
    for _ in range(10):
        miss = matrix @ x - right
        noise = np.clip(1.48 * np.median(np.abs(miss)), 0.0012, 0.02)
        weighted = matrix * (1 / (1 + (miss / (1.5 * noise)) ** 2) ** 2)[:, None]
        square = weighted.T @ matrix + np.eye(2) * 1e-6
        x = np.linalg.solve(square, weighted.T @ right + 1e-6 * start)
    return x, np.linalg.inv(square) * noise**2


class DirectionFilter:
    """Joins the pairs of images into one direction of travel, pair by pair.

    This is a Kalman filter. Between two pairs, the direction may change with the driven distance, and without new
    pairs it goes back to straight ahead.
    """

    CHANGE = 0.12 * RAD  # how fast the direction changes, per square root of a metre
    USUAL = 1.5 * RAD  # usual size of the angles
    FORGET = 40.0  # metres over which an old direction fades
    HIDDEN = np.diag([1.3, 1.0]) * (2.5 * RAD) ** 2  # error of a pair that its matches do not show, left and up
    CARE = 6.0  # factor on the covariance that the matches show
    LARGEST = 3.0  # pairs that are further off than this many standard deviations lose weight
    FEWEST = 12  # equations

    def __init__(self, distance: float = 0.0) -> None:
        self.tangents = np.zeros(2)  # left, up
        self.covariance = np.eye(2) * self.USUAL**2
        self.distance = distance

    def add(self, equations: np.ndarray, distance: float) -> None:
        """Takes the equations of a pair whose later image was made at the driven distance (m)."""
        if len(equations) < self.FEWEST:
            return
        driven = max(distance - self.distance, 0)
        self.distance = distance
        keep = np.exp(-driven / self.FORGET)
        x = self.tangents * keep
        growth = self.CHANGE**2 * driven + (1 - keep * keep) * self.USUAL**2
        P = self.covariance * keep * keep + np.eye(2) * growth

        measured, noise = solve_pair(equations, x)
        noise = noise * self.CARE + self.HIDDEN
        off = measured - x
        surprise = float(off @ np.linalg.solve(P + noise, off))
        if surprise > self.LARGEST**2:
            noise = noise * (surprise / self.LARGEST**2)
        gain = P @ np.linalg.inv(P + noise)
        self.tangents = x + gain @ off
        self.covariance = (np.eye(2) - gain) @ P

    @property
    def angles(self) -> np.ndarray:
        """Direction of travel now, degrees up and left."""
        return np.degrees(np.arctan(self.tangents[::-1]))


def drive_equations(drive: Drive, pair: ImagePair) -> np.ndarray:
    """Equations of a pair of images of a drive, see pair_equations()."""
    driven = drive.distance[pair.second] - drive.distance[pair.first]
    return pair_equations(
        pair, drive.attitude[pair.first], drive.attitude[pair.second], drive.camera_in_vehicle, driven
    )


def solve_direction(drive: Drive, pairs: list[ImagePair]) -> np.ndarray:
    """Direction of travel at every image, n x 2, degrees up and left. pairs: result of match_drive()."""
    state, ending = DirectionFilter(drive.distance[0]), pairs_by_end(pairs)
    out = np.zeros((len(drive), 2))
    for i in range(len(drive)):
        for pair in ending.get(i, []):
            state.add(drive_equations(drive, pair), drive.distance[i])
        out[i] = state.angles
    return out


def single_directions(drive: Drive, pairs: list[ImagePair]) -> np.ndarray:
    """Direction of travel from every pair alone, without the filter (m x 2, degrees up and left).

    On a firm and level road, the median of the first column is the mounting angle of the vehicle.
    """
    equations = [drive_equations(drive, pair) for pair in pairs]
    solved = [solve_pair(e, np.zeros(2))[0] for e in equations if len(e) >= DirectionFilter.FEWEST]
    return np.degrees(np.arctan(np.array(solved).reshape(-1, 2)[:, ::-1]))
