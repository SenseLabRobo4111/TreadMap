"""How far a reconstruction is off, judged by the lidar and by the wheels.

Ground that is seen: the height error of a pixel is the height of the reconstructed point minus the height of the
lidar point on the same ray, without its sign. Ground that carries: the places where the wheels stand later are the
truth for the image taken before. Places that something hides in the image are left out.

A value is the mean over the pixels of an image, then over the images of a drive, the drives of a data set and the
data sets. The intervals come from drawing pieces of 10 m of the way again.

All lengths are in metres. The drive has to be ready (motion.prepare). The direction of travel plays no role here.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .drive import HEIGHT, WIDTH, Drive
from .heightmap import HeightGrid
from .motion import key_images

FIRST_KEY_IMAGE = 8  # the key images before it have too little past
NEAREST, FARTHEST = 2.0, 12.0  # depth of the ground that is judged
GROUND_BAND = 0.8  # distance from the standing plane within which a point is ground
FEWEST_PIXELS = 300  # images with less lidar ground are left out
LATER = (1.5, 11.0)  # the wheels stand this far ahead later, metres driven
NEAREST_PLACE = 1.3  # smallest depth of a place where the wheels stand later
FEWEST_POSES, FEWEST_PLACES = 4, 6  # with fewer later poses or places, an image says nothing about the carrying ground
CELL = 0.2  # size of the cells of all maps
MARGIN = 14.0  # the maps reach this far beyond the way
LEAST_WEIGHT = 0.05  # cells with a smaller sum of the weights are unknown
BESIDE_WAY = 20  # the map error counts cells up to this many cells beside the way
PIECE = 10.0  # length of the pieces that are drawn again
DRAWS = 4000


def empty_grid(drive: Drive) -> HeightGrid:
    """Grid that covers the true path and its surroundings."""
    path = drive.true_path[:, :2]
    corner = path.min(0) - MARGIN
    return HeightGrid(corner, ((path.max(0) + MARGIN - corner) / CELL).astype(int) + 1, CELL)


def compare_maps(drive: Drive, own: HeightGrid, true: HeightGrid) -> tuple[np.ndarray, np.ndarray]:
    """Difference of two maps in all cells near the way, and how far the vehicle had driven there."""
    path = drive.true_path[:, :2]
    way = np.zeros(true.shape, np.uint8)
    way[tuple(((path - true.corner) / CELL).astype(int).T)] = 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BESIDE_WAY + 1, 2 * BESIDE_WAY + 1))
    height = true.height(LEAST_WEIGHT)
    x, y = np.nonzero(np.isfinite(height) & (cv2.dilate(way, disc) > 0))
    _, nearest = cKDTree(path).query(np.stack([x, y], 1) * CELL + true.corner + CELL / 2)
    return (own.height(LEAST_WEIGHT) - height)[x, y], drive.true_distance[nearest]


def median_around(depth: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Median of the known depth in 7 x 5 pixels around some pixels. nan where less than two of them are known.

    depth: 320 x 512, 0 where the lidar has no point. x, y: columns and rows.
    """
    padded = np.full((HEIGHT + 4, WIDTH + 6), np.nan, np.float32)
    padded[2:-2, 3:-3] = np.where(depth > 0.5, depth, np.nan)
    around = np.lib.stride_tricks.sliding_window_view(padded, (5, 7))[y, x].reshape(-1, 35)
    enough = np.isfinite(around).sum(1) > 1
    out = np.full(len(around), np.nan, np.float32)
    out[enough] = np.nanmedian(around[enough], 1)
    return out


class Judge:
    """The truth of one drive: lidar depth of the ground, and places where the wheels stand later."""

    def __init__(self, drive: Drive) -> None:
        if drive.true_path is None or drive.true_pixel is None:
            raise ValueError(f"{drive.name} has no truth from a lidar, see docs/DATA.md")
        v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
        x = (u + 0.5 - drive.lens[0, 2]) / drive.lens[0, 0]
        y = (v + 0.5 - drive.lens[1, 2]) / drive.lens[1, 1]
        self.drive = drive
        self.rays = np.stack([x, y, np.ones(u.shape)], -1).reshape(-1, 3)
        # metres that a ray goes down per metre of depth, negative above the horizon
        self.down = -(self.rays @ drive.up)
        self.wheels = np.array([[0, side, -drive.origin_height] for side in (-drive.half_track, drive.half_track)])
        self.ground = self.lidar_ground()  # height in cells, nan where it was never seen

    def ground_pixels(self, i: int, nearest: float = NEAREST) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of image i in which the lidar sees ground, and their depth."""
        depth = self.drive.true_depth(i).ravel()
        above = self.drive.camera_height - depth * self.down
        pixels = np.flatnonzero((depth > nearest) & (depth < FARTHEST) & (np.abs(above) < GROUND_BAND))
        return pixels, depth[pixels]

    def points(self, i: int, pixels: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Points that pixels of image i show, in the axes of the true path."""
        camera = self.drive.true_camera[i]
        return (self.rays[pixels] * depth[:, None]) @ camera[:3, :3].T + camera[:3, 3]

    def in_image(self, i: int, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Column, row and depth of points of the true path in image i."""
        camera, lens = self.drive.true_camera[i], self.drive.lens
        seen = (points - camera[:3, 3]) @ camera[:3, :3]
        depth = np.maximum(seen[:, 2], 0.1)
        return lens[0, 0] * seen[:, 0] / depth + lens[0, 2], lens[1, 1] * seen[:, 1] / depth + lens[1, 2], depth

    def lidar_ground(self) -> np.ndarray:
        """Height of the lidar ground of the whole drive in the cells of empty_grid()."""
        grid = empty_grid(self.drive)
        for i in key_images(self.drive):
            pixels, depth = self.ground_pixels(i, nearest=1.5)
            grid.add(self.points(i, pixels, depth), 1 / depth**2)
        self.corner = grid.corner
        return grid.height(LEAST_WEIGHT).astype(np.float32)

    def visible(self, i: int, places: np.ndarray) -> np.ndarray:
        """Which places (n x 3) the camera can see in image i.

        A hedge in a bend can stand between the camera and a place. The lidar depth around the place is then more than
        20 % shorter. The test takes the lidar ground above the place, so it does not depend on how deep the wheels
        sink.
        """
        cell = np.floor((places[:, :2] - self.corner) / CELL).astype(int)
        cell = np.clip(cell, 0, np.array(self.ground.shape) - 1)
        surface = np.fmax(self.ground[cell[:, 0], cell[:, 1]], places[:, 2])
        x, y, expected = self.in_image(i, np.c_[places[:, :2], surface])
        x, y = x.astype(int), y.astype(int)
        inside = np.flatnonzero((x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT))
        around = median_around(self.drive.true_depth(i), x[inside], y[inside])
        out = np.ones(len(places), bool)
        out[inside] = ~(around < 0.8 * expected[inside])  # a place without lidar points around it counts as seen
        return out

    def later_places(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of image i where the wheels stand later, and the depth of these places. Empty if there are few."""
        drive, driven = self.drive, self.drive.true_distance
        later = np.flatnonzero((driven > driven[i] + LATER[0]) & (driven < driven[i] + LATER[1]))
        later = later[(later > i) & (later < drive.next_doubtful[i])][::2]
        places = drive.true_path[later][:, None] + np.einsum("nij,kj->nki", drive.true_attitude[later], self.wheels)
        places = places.reshape(-1, 3)
        x, y, depth = self.in_image(i, places)
        seen = (depth > NEAREST_PLACE) & (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        seen[seen] = self.visible(i, places[seen])
        if len(later) < FEWEST_POSES or seen.sum() < FEWEST_PLACES:
            return np.zeros(0, int), np.zeros(0)
        return y[seen].astype(int) * WIDTH + x[seen].astype(int), depth[seen]


@dataclass
class DriveErrors:
    """Errors of one method on one drive. One value per judged image, for the map one value per cell."""

    image: np.ndarray  # number of the image in the drive
    distance: np.ndarray  # driven when the image was taken
    seen: np.ndarray  # height error of the ground that is seen
    carries: np.ndarray  # height error of the ground that carries, nan if no later place is visible
    shape: np.ndarray  # height error of the seen ground after the best size of the image
    size: np.ndarray  # natural logarithm of predicted over true depth, 0.05 means 5 % too far away
    within_10cm: np.ndarray  # share of the pixels with a height error below 10 cm
    map: np.ndarray  # height error of the joined map, nan where the method saw nothing
    map_distance: np.ndarray  # driven at the nearest point of the way


def score_drive(drive: Drive, keys: np.ndarray, depth: np.ndarray, gap: np.ndarray | None = None) -> DriveErrors:
    """Errors of a method on one drive.

    keys: numbers of its key images in the drive (n). depth: depth of the seen ground in these images, n x 320 x 512.
    gap: natural logarithm of the depth of the carrying ground over the depth of the seen ground (n). None: the method
    gives one ground only, it is used for both.
    """
    if np.shape(depth) != (len(keys), HEIGHT, WIDTH):
        raise ValueError(f"The depth maps have the shape {np.shape(depth)}, not {(len(keys), HEIGHT, WIDTH)}")
    judge = Judge(drive)
    slope = np.abs(judge.down)  # metres of height per metre of depth, the same above and below the horizon
    own_map, true_map = empty_grid(drive), empty_grid(drive)
    gap = np.zeros(len(keys), np.float32) if gap is None else np.asarray(gap, np.float32)
    rows = []
    for q in range(FIRST_KEY_IMAGE, len(keys)):
        i = int(keys[q])
        pixels, true = judge.ground_pixels(i)
        if len(pixels) < FEWEST_PIXELS:
            continue
        thin = (pixels % 2 == 0) & (pixels // WIDTH % 2 == 0)  # every second row and column is enough for the maps
        true_map.add(judge.points(i, pixels[thin], true[thin]), 1 / true[thin] ** 2)
        predicted = np.asarray(depth[q]).ravel()
        found = predicted[pixels].astype(np.float32)
        if not np.isfinite(found).all():
            continue
        found = np.maximum(found, 1e-4)
        own_map.add(judge.points(i, pixels[thin], found[thin]), 1 / true[thin] ** 2)

        error = np.abs(found - true) * slope[pixels]
        size = np.median(np.log(found / true))
        shape = np.abs(found * np.exp(-size) - true) * slope[pixels]
        carries = np.nan
        places, expected = judge.later_places(i)
        if len(places):
            carrying = np.maximum(predicted[places].astype(np.float32), 1e-4) * np.exp(gap[q])
            carries = np.mean(np.abs(carrying - expected) * slope[places])
        rows.append((i, error.mean(), carries, shape.mean(), size, np.mean(error < 0.10)))
    image, seen, carries, shape, size, within = np.array(rows, np.float32).reshape(-1, 6).T
    image = image.astype(int)
    map_error, map_distance = compare_maps(drive, own_map, true_map)
    return DriveErrors(
        image, drive.true_distance[image], seen, carries, shape, size, within, np.abs(map_error), map_distance
    )


def measured(errors: DriveErrors, measure: str, counted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values of one measure on a drive, and how far the vehicle had driven at each of them.

    measure: seen, carries, shape and map in cm, size (without its sign) and within_10cm in %. counted: for every judged
    image whether it counts. The map counts in pieces of 10 m of which more than 90 % of the images count.
    """
    if measure == "map":
        values, distance = errors.map, errors.map_distance
        piece = (errors.distance / PIECE).astype(int)
        share = np.bincount(piece, counted) / np.maximum(np.bincount(piece), 1)
        counted = np.isin((distance / PIECE).astype(int), np.flatnonzero(share > 0.9))
    else:
        values, distance = getattr(errors, measure), errors.distance
        values = np.abs(values) if measure == "size" else values
    counted = counted & np.isfinite(values)
    return values[counted] * 100, distance[counted]


@dataclass
class Mean:
    """Mean over the drives of a data set."""

    value: float
    low: float  # 95 % interval
    high: float
    drives: list[float | None]  # mean of every drive, None if it has no value


def drawn_means(values: np.ndarray, distance: np.ndarray, seed: int) -> np.ndarray:
    """Means of one drive after its pieces of 10 m have been drawn again, one for every draw.

    The same seed gives the same draw for every method, so that methods can be compared in pairs.
    """
    _, piece = np.unique((distance / PIECE).astype(int), return_inverse=True)
    total, count = np.bincount(piece, values), np.bincount(piece)
    drawn = np.random.default_rng(seed).integers(0, len(count), (DRAWS, len(count)))
    return total[drawn].sum(1) / count[drawn].sum(1)


def mean_over_drives(drives: list[tuple[np.ndarray, np.ndarray]]) -> Mean | None:
    """Mean over the images of each drive, then over the drives. drives: results of measured(), some may be empty.

    None if no drive has a value.
    """
    means = [float(values.mean()) if len(values) else None for values, _ in drives]
    draws = [drawn_means(*drive, seed=100 + n) for n, drive in enumerate(drives) if len(drive[0])]
    if not draws:
        return None
    low, high = np.percentile(np.mean(draws, 0), (2.5, 97.5))
    return Mean(float(np.mean([mean for mean in means if mean is not None])), float(low), float(high), means)
