"""Joins the depth maps of a drive into one height map with colours.

Every depth map is laid into the world with the pose of its camera. All points in the same cell are averaged, near
views count more. The map can be written as a coloured surface (.ply).

Axes of a map: x along the way, y to the left, z up. All lengths are in metres. All functions take a drive that
motion.prepare() has made ready.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .drive import WIDTH, Drive, driven_distance

FIRST_KEY_IMAGE = 8  # the key images before it have too little past
LOOK_AHEAD = 12.0  # images from this far before a piece of the way still see it
NEAREST, FARTHEST = 1.3, 11.0  # depth of the pixels that are laid out
GROUND_BAND = 0.9  # distance from the standing plane within which a point is ground
LARGEST_STEP = 0.03  # a larger step in height from pixel to pixel is the edge of a thing
ENLARGED = (1024, 640)  # width and height of depth maps and images while they are laid out, pixels
HALF_DIAGONAL = 604.0  # of the enlarged images, pixels
FIRST_GROUND_ROW = 300  # below this row, the enlarged images show ground
VIGNETTING = 0.55  # how much the corners of the images are darkened by the lens


class HeightGrid:
    """Weighted mean height of points in square cells."""

    def __init__(self, corner: np.ndarray, shape: tuple[int, int], cell: float):
        """corner: smallest x and y. shape: number of cells in x and y. cell: size of a cell."""
        self.corner = np.asarray(corner, float)
        self.shape = (int(shape[0]), int(shape[1]))
        self.cell = cell
        self.weight = np.zeros(self.shape[0] * self.shape[1])
        self.total = np.zeros_like(self.weight)

    def locate(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Number of the cell under every place (n x 2 or n x 3), and which places lie on the grid."""
        cell = np.floor((places[:, :2] - self.corner) / self.cell).astype(int)
        inside = (cell >= 0).all(1) & (cell < self.shape).all(1)
        return cell[:, 0] * self.shape[1] + cell[:, 1], inside

    def sum(self, cell: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Sum of the values that fall into each cell."""
        return np.bincount(cell, values, minlength=len(self.weight))

    def add(self, points: np.ndarray, weight: np.ndarray) -> None:
        """Adds points (n x 3) with their weights (n)."""
        cell, inside = self.locate(points)
        self.total += self.sum(cell[inside], weight[inside] * points[inside, 2])
        self.weight += self.sum(cell[inside], weight[inside])

    def height(self, least: float) -> np.ndarray:
        """Mean height of each cell, nan where the weights add up to `least` or less."""
        mean = self.total / np.maximum(self.weight, 1e-9)
        return np.where(self.weight > least, mean, np.nan).reshape(self.shape)


@dataclass
class MapFrame:
    """Where a height map lies in the axes of the path."""

    origin: np.ndarray  # place of x = y = z = 0 of the map
    axes: np.ndarray  # 3 x 3, the rows are the x, y and z axis of the map
    shape: tuple[int, int]  # cells along x and y, y = 0 is in the middle
    cell: float  # size of a cell

    def to_map(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.axes.T

    def to_world(self, points: np.ndarray) -> np.ndarray:
        return points @ self.axes + self.origin


@dataclass
class HeightMap:
    """Height and colour of the ground in square cells."""

    height: np.ndarray  # nx x ny, nan where nothing was seen
    colour: np.ndarray  # nx x ny x 3, red, green and blue from 0 to 255
    frame: MapFrame

    def points(self) -> np.ndarray:
        """Middle of every cell in the axes of the path, nx x ny x 3."""
        nx, ny = self.frame.shape
        x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) - ny // 2 + 0.5, indexing="ij")
        return self.frame.to_world(np.stack([x * self.frame.cell, y * self.frame.cell, self.height], -1))

    def save_ply(self, path: str | Path) -> None:
        """Writes the map as a surface of coloured triangles, in the axes of the path."""
        known = np.isfinite(self.height)
        number = np.cumsum(known.ravel()).reshape(known.shape) - 1
        square = known[:-1, :-1] & known[1:, :-1] & known[1:, 1:] & known[:-1, 1:]
        a, b, c, d = (n[square] for n in (number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]))
        corners = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])

        vertices = np.empty(known.sum(), dtype=[("place", "<f4", 3), ("colour", "u1", 3)])
        vertices["place"] = self.points()[known]
        vertices["colour"] = np.clip(self.colour[known], 0, 255)
        faces = np.empty(len(corners), dtype=[("count", "u1"), ("corners", "<i4", 3)])
        faces["count"] = 3
        faces["corners"] = corners

        header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}"]
        header += [f"property float {name}" for name in "xyz"]
        header += [f"property uchar {name}" for name in ("red", "green", "blue")]
        header += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
        with open(path, "wb") as file:
            file.write(("\n".join(header) + "\n").encode())
            file.write(vertices.tobytes())
            file.write(faces.tobytes())


def path_and_cameras(drive: Drive) -> tuple[np.ndarray, np.ndarray]:
    """Path of the vehicle (n x 3) and poses of the camera (n x 4 x 4).

    The true ones, so that only the depth of a method shows in its map. The own ones in a drive without truth.
    """
    if drive.true_path is not None and drive.true_camera is not None:
        return drive.true_path, drive.true_camera
    cameras = np.tile(np.eye(4), (len(drive), 1, 1))
    cameras[:, :3, :3] = drive.attitude @ drive.camera_in_vehicle[:3, :3]
    cameras[:, :3, 3] = drive.path + drive.attitude @ drive.camera_in_vehicle[:3, 3]
    return drive.path, cameras


def strip_along_way(drive: Drive, start: float, length: float, cell: float = 0.06, half_width: float = 6.6) -> MapFrame:
    """Frame of a straight strip along a piece of the way. start and length: metres driven."""
    path, _ = path_and_cameras(drive)
    first, last = np.searchsorted(driven_distance(path), [start, start + length])
    piece = path[first:last]
    ahead = piece[-1, :2] - piece[0, :2]
    ahead /= np.linalg.norm(ahead)
    axes = np.array([[ahead[0], ahead[1], 0.0], [-ahead[1], ahead[0], 0.0], [0.0, 0.0, 1.0]])
    middle = np.median((piece - piece[0]) @ axes.T[:, 1])
    origin = piece[0] + axes.T @ np.array([0.0, middle, 0.0])
    covered = ((piece[-1] - origin) @ axes.T)[0]
    return MapFrame(origin, axes, (int(covered / cell), 2 * int(half_width / cell)), cell)


def even_brightness(image: np.ndarray) -> np.ndarray:
    """Takes out dark corners and changes of the exposure, which would draw seams on the map."""
    width, height = ENLARGED
    v, u = np.mgrid[0:height, 0:width]
    radius = np.sqrt((u - width / 2) ** 2 + (v - height / 2) ** 2) / HALF_DIAGONAL
    image = image.astype(np.float32) + 1
    ground = np.median(image.mean(-1)[FIRST_GROUND_ROW:])
    return np.clip(image * (1 + VIGNETTING * radius**2)[..., None] * (118.0 / (ground * 1.12)), 0, 255)


def edges(above: np.ndarray) -> np.ndarray:
    """Pixels between two things, such as the ground and a tree far behind it. Their height is made up."""
    steps = [np.abs(cv2.Sobel(above, cv2.CV_32F, dx, dy, ksize=3)) for dx, dy in ((1, 0), (0, 1))]
    jump = np.maximum(*steps) / 8 > LARGEST_STEP
    return cv2.dilate(jump.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def ground_pixels(drive: Drive, down: np.ndarray, depth: np.ndarray, sparse: bool) -> tuple[np.ndarray, np.ndarray]:
    """Enlarged depth map, and which of its pixels show ground.

    down: metres that the ray of each enlarged pixel goes down per metre of depth. sparse: lidar depth, 0 where there
    is no point.
    """
    flags = cv2.INTER_NEAREST if sparse else cv2.INTER_LINEAR
    depth = cv2.resize(np.asarray(depth, np.float32), ENLARGED, interpolation=flags)
    above = drive.camera_height - depth * down
    ground = (depth > NEAREST) & (depth < FARTHEST) & (np.abs(above) < min(GROUND_BAND, 0.9 * drive.camera_height))
    if not sparse:
        ground &= ~edges(above.astype(np.float32))
    return depth, ground


def join_depth_maps(
    drive: Drive,
    keys: np.ndarray,
    depth: np.ndarray | None,
    frame: MapFrame,
    start: float = 0.0,
    end: float = np.inf,
) -> HeightMap:
    """Lays the depth maps of the key images between start and end (metres driven) into one map.

    keys: numbers of the key images in the drive. depth: one map of 320 x 512 for each of them, None takes the lidar.
    """
    path, cameras = path_and_cameras(drive)
    distance = driven_distance(path)
    width, height = ENLARGED
    v, u = np.mgrid[0:height, 0:width]
    scale, lens = width / WIDTH, drive.lens
    x = ((u + 0.5) / scale - lens[0, 2]) / lens[0, 0]
    y = ((v + 0.5) / scale - lens[1, 2]) / lens[1, 1]
    rays = np.stack([x, y, np.ones(u.shape)], -1).astype(np.float32)
    down = -(rays @ drive.up).astype(np.float32)
    fade = np.minimum(np.minimum(u, width - 1 - u) / 160, np.minimum(height - 1 - v, 200) / 110).clip(0.02, 1)

    grid = HeightGrid((0.0, -(frame.shape[1] // 2) * frame.cell), frame.shape, frame.cell)
    colour, colour_weight = np.zeros((len(grid.weight), 3)), np.zeros(len(grid.weight))
    for q in range(FIRST_KEY_IMAGE, len(keys)):
        i = int(keys[q])
        if not start - LOOK_AHEAD <= distance[i] <= end:
            continue
        lidar = depth is None
        z, ground = ground_pixels(drive, down, drive.true_depth(i) if lidar else depth[q], sparse=lidar)
        z = z[ground]
        points = (rays[ground] * z[:, None]) @ cameras[i, :3, :3].T + cameras[i, :3, 3]
        points = frame.to_map(points)
        grid.add(points, 1 / np.maximum(z, 1) ** 2)

        cell, inside = grid.locate(points)
        image = even_brightness(cv2.resize(drive.image(i), ENLARGED, interpolation=cv2.INTER_AREA))
        weight = (fade[ground] / np.maximum(z, 1) ** 3)[inside]
        colour_weight += grid.sum(cell[inside], weight)
        for channel in range(3):
            colour[:, channel] += grid.sum(cell[inside], weight * image[..., channel][ground][inside])
    colour = (colour / np.maximum(colour_weight, 1e-9)[:, None]).reshape(*frame.shape, 3)
    return HeightMap(grid.height(least=1e-3), colour, frame)
