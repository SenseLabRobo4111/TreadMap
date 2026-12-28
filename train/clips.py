"""Clips for the training: twelve images of a drive with their lidar depth, and the disturbances of the training.

A clip ends at a random image of a random drive. Its images follow each other after a fixed part of the height of the
camera, so that a low and a high vehicle see the same picture. Half of the clips are mirrored. Many get another size
of the world, a narrower lens, a path that the wheels have counted wrong, blur, other colours and noise.

The drives have to be prepared with lidar depth, see docs/DATA.md.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

from treadmap import contact, motion
from treadmap.config import Config
from treadmap.data_sets import FOMO
from treadmap.drive import HEIGHT, WIDTH, Drive, map_array
from treadmap.rulers import Lens, View

IMAGES = 12  # in every clip
LONGEST = 900  # images of the recording that a clip may span, so clips do not reach over a long stop

# Beginnings of the names of the drives. Everything else is for the test and never read here, but see TEST_ROUTE.
TRAINING = ("green_", "jackal_", "magenta_", "orange_", "red_", "walker_", "yellow_")
VALIDATION = (
    "go_lot",
    "green_2025-08-20",
    "magenta_2025-01-30",
    "rellis_00000",
    "rellis_00002",
    "tail_cal",
    "yellow_2025-03-10",
    "yellow_2025-11-03",
)
TEST_ROUTE = "blue_"  # other routes of FoMo share some paths with this one
KEEP_AWAY = 20.0  # metres around the test route that are left out of the training

EMPTY_ROWS = {"jackal_": 17.5}  # black rows above and below the images of these drives, in pixels
LONGEST_WAY = 600.0  # longer drives are drawn as often as one of this length, metres


@dataclass
class Clip:
    """Some images of a drive (n), the newest one last. Lengths are in metres.

    R turns vectors from the axes of a camera (x right, y down, z forward) into fixed axes, C is the place of the
    camera in them. The own path and the true path have fixed axes of their own.
    """

    name: str  # of the drive
    images: Tensor  # n, 3, 320, 512, red, green and blue in 0..1
    depth: Tensor  # n, 320, 512, lidar depth along the optical axis, 0 where there is no point
    lens: Tensor  # 3, 3, pixels
    R: Tensor  # n, 3, 3, cameras on the own path
    C: Tensor  # n, 3
    true_R: Tensor  # n, 3, 3, cameras on the true path
    true_C: Tensor  # n, 3
    up: Tensor  # 3, direction away from the ground under the newest image, in the axes of the camera
    height: float  # of the camera above this ground

    def to(self, device: torch.device | str) -> Clip:
        """The same clip in another memory."""
        moved = {name: value.to(device) for name, value in vars(self).items() if torch.is_tensor(value)}
        return replace(self, **moved)

    def scaled(self, size: float) -> Clip:
        """The same images in a world that is `size` times as large."""
        lengths = {name: getattr(self, name) * size for name in ("depth", "C", "true_C", "height")}
        return replace(self, **lengths)

    def mirrored(self) -> Clip:
        """The clip in a mirror: left is right."""
        fixed, camera = torch.diag(torch.tensor([1.0, -1, 1])), torch.diag(torch.tensor([-1.0, 1, 1]))
        lens = self.lens.clone()
        lens[0, 2] = WIDTH - lens[0, 2]
        return replace(
            self,
            images=self.images.flip(-1),
            depth=self.depth.flip(-1),
            lens=lens,
            R=fixed @ self.R @ camera,
            C=self.C @ fixed,
            true_R=fixed @ self.true_R @ camera,
            true_C=self.true_C @ fixed,
            up=camera @ self.up,
        )


# ------------------------------------------------------------------------------------------------ drives


@dataclass
class Source:
    """A drive of the training."""

    drive: Drive
    large: Drive | None  # the same drive with images of twice the size, for the narrow lenses

    def chance(self, favour: dict[str, float]) -> float:
        """How often the drive is drawn. favour: factors for beginnings of names."""
        length = min(self.drive.distance[-1] * (1 - self.drive.doubtful.mean()), LONGEST_WAY)
        return length * next((v for start, v in favour.items() if self.drive.name.startswith(start)), 1.0)


def ready_drive(file: Path, directions: Path) -> Drive:
    """A drive that is ready for the method. Its direction of travel is kept in the folder `directions`."""
    drive, known = Drive.load(file), directions / f"{file.stem}.npy"
    if drive.true_path is None or drive.true_pixel is None:
        raise ValueError(f"{file} has no truth from a lidar, see docs/DATA.md")
    if drive.legs or known.exists():
        return motion.prepare(drive, None if drive.legs else np.load(known))
    print(f"{drive.name}: the direction of travel is found from the images", flush=True)
    drive = motion.prepare(drive, check_gyroscope=False)
    directions.mkdir(parents=True, exist_ok=True)
    np.save(known, drive.direction)
    return drive


def leave_out_test_route(drives: list[Drive], test: list[Path]) -> None:
    """Marks all images close to the test route as doubtful, so that no clip shows these places.

    Only the drives of FoMo have satellite positions in the same axes.
    """
    drives = [drive for drive in drives if re.match(FOMO, drive.name)]
    if drives and not test:
        print(f"There is no drive {TEST_ROUTE}*, so places of the test route stay in the training", flush=True)
    if not drives or not test:
        return
    route = cKDTree(np.concatenate([Drive.load(file).satellite_path[:, :2] for file in test]))
    for drive in drives:
        drive.doubtful = drive.doubtful | (route.query(drive.satellite_path[:, :2])[0] < KEEP_AWAY)


def load_drives(
    folders: list[Path],
    directions: Path,
    large: Path | None = None,
    training: tuple[str, ...] = TRAINING,
    validation: tuple[str, ...] = VALIDATION,
) -> tuple[list[Source], list[Drive]]:
    """Drives of the training and of the validation, found by the beginnings of their names.

    directions: folder with the directions of travel, <name>.npy. Missing ones are solved and stored there.
    large: folder with the images of the same drives in twice the size, files <name>.npz with the fields J and Jo.
    """
    files = sorted(file for folder in folders for file in folder.glob("*.npz"))
    judges = [ready_drive(file, directions) for file in files if validation and file.name.startswith(validation)]
    known, sources = {drive.name for drive in judges}, []
    for file in files:
        if file.stem in known or not file.name.startswith(training):
            continue
        drive, sharp = ready_drive(file, directions), large / file.name if large else None
        if sharp and sharp.exists():
            sharp = replace(drive, jpeg=map_array(sharp, "J"), jpeg_start=map_array(sharp, "Jo"))
            sources.append(Source(drive, sharp))
        else:
            sources.append(Source(drive, None))
    leave_out_test_route([source.drive for source in sources], [f for f in files if f.name.startswith(TEST_ROUTE)])
    print(f"{len(sources)} drives for the training, {len(judges)} for the validation", flush=True)
    return sources, judges


# ------------------------------------------------------------------------------------------ disturbances


@dataclass(frozen=True)
class Changes:
    """How the clips of a training are drawn and what is changed in them. Mirrors, blur and brightness always are."""

    gaps: tuple[float, float]  # smallest and largest distance between two images, in heights of the camera
    lens: float = 1.0  # part of the clips that may get a narrower lens and another size of the world
    way: bool = False  # the wheels count the way wrong
    colours: bool = False  # other colours, another contrast and noise


@dataclass
class Crop:
    """A part of the image that is enlarged to the full size, as if the camera had a narrower lens."""

    left: float = 0.0  # pixels
    above: float = 0.0
    zoom: float = 1.0

    def lens(self, K: np.ndarray) -> np.ndarray:
        """Lens matrix of the enlarged part."""
        K = K.copy()
        K[:2, :2] *= self.zoom
        K[:2, 2] = (K[:2, 2] - (self.left, self.above)) * self.zoom
        return K

    def image(self, source: Source, i: int) -> np.ndarray:
        """Image i of the drive, enlarged. Large zooms take the larger image if there is one."""
        if self.zoom <= 1:
            return source.drive.image(i)
        large = source.large is not None and self.zoom > 1.25
        image = (source.large if large else source.drive).image(i)
        zoom = self.zoom * WIDTH / image.shape[1]
        shift = np.array([[zoom, 0, -self.left * self.zoom], [0, zoom, -self.above * self.zoom]])
        return cv2.warpAffine(image, shift, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)

    def depth(self, depth: np.ndarray) -> np.ndarray:
        """Lidar depth of the enlarged part. Every point keeps its depth and moves to its new pixel."""
        if self.zoom <= 1:
            return depth
        rows, columns = np.nonzero(depth)
        x = ((columns + 0.5 - self.left) * self.zoom).astype(int)
        y = ((rows + 0.5 - self.above) * self.zoom).astype(int)
        inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        out = np.zeros_like(depth)
        out[y[inside], x[inside]] = depth[rows[inside], columns[inside]]
        return out


def choose_crop(source: Source, rng: np.random.Generator, narrower: bool) -> Crop:
    """The whole image, or a part of it around the horizon in the direction of the vehicle.

    narrower: two of three images get a zoom of up to 4, or of up to 2.4 if there are no larger images.
    """
    drive, empty = source.drive, next((v for k, v in EMPTY_ROWS.items() if source.drive.name.startswith(k)), 0.0)
    zoom = 1.0
    if narrower and rng.random() >= 0.35:
        zoom = float(np.exp(rng.uniform(0, np.log(2.4 if source.large is None else 4.0))))
    if empty:
        zoom = max(zoom, 1.125)  # cuts the black rows away
    if zoom == 1:
        return Crop()
    width, height, K = WIDTH / zoom, HEIGHT / zoom, drive.lens
    ahead = drive.camera_in_vehicle[:3, :3].T @ np.array([1.0, 0, 0])
    x, y = K[0, 0] * ahead[0] / ahead[2] + K[0, 2], K[1, 1] * ahead[1] / ahead[2] + K[1, 2]
    left = np.clip(x - width * np.clip(rng.normal(0.5, 0.17), 0.1, 0.9), 0, WIDTH - width)
    above = np.clip(y - height * rng.uniform(0.15, 0.6), 0, HEIGHT - height)
    if empty:
        above = np.clip(above, empty, HEIGHT - empty - height)
    return Crop(float(left), float(above), zoom)


def own_way(drive: Drive, index: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    """Places of the vehicle on its own path at the images `index`, metres from the first one (n x 3).

    rng: the wheels count a little too much or too little, and in one of five clips far too much or too little on a
    part of the way.
    """
    steps = np.diff(drive.path[index[0] : index[-1] + 1], axis=0)
    if rng is not None:
        steps = steps * (1 + rng.normal(0, 0.015))
        if rng.random() < 0.2 and len(steps) > 6:
            first = rng.integers(0, len(steps) - 3)
            last = first + rng.integers(3, max(4, len(steps) // 2) + 1)
            steps[first:last] *= rng.choice([rng.uniform(1.15, 2.2), rng.uniform(0.3, 0.85)])
    return np.r_[np.zeros((1, 3)), np.cumsum(steps, axis=0)][index - index[0]]


def shaken(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Every second image is blurred by motion, and all of them get darker or brighter. images: n, rows, columns, 3."""
    images = images.copy()
    for i in range(len(images)):
        if rng.random() < 0.5:
            size = int(rng.integers(3, 12))
            line = np.zeros((size, size), np.float32)
            line[size // 2] = 1 / size
            middle = (size / 2 - 0.5, size / 2 - 0.5)
            line = cv2.warpAffine(line, cv2.getRotationMatrix2D(middle, float(rng.uniform(0, 180)), 1), (size, size))
            images[i] = cv2.filter2D(images[i], -1, line / max(line.sum(), 1e-3))
    return np.clip(images.astype(np.float32) * rng.uniform(0.45, 1.35), 0, 255).astype(np.uint8)


def other_camera(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The images as another camera would show them: grey or other colours, another contrast, noise."""
    x = images.astype(np.float32) / 255
    if rng.random() < 0.25:
        x = np.repeat((x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None], 3, -1)
    elif rng.random() < 0.6:
        grey = x.mean(-1, keepdims=True)
        x = grey + (x - grey) * float(rng.uniform(0.4, 1.5))
        x = x * np.exp(rng.normal(0, 0.07, 3)).astype(np.float32)
    if rng.random() < 0.6:
        x = np.clip(x, 1e-4, 1) ** float(np.exp(rng.uniform(-0.45, 0.45)))
    if rng.random() < 0.25:
        x = x + rng.normal(0, float(rng.uniform(0.005, 0.03)), x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ clips


def images_before(drive: Drive, last: int, gap: float) -> np.ndarray | None:
    """Numbers of twelve images that end at `last`, one for every `gap` metres. None if the drive begins too late."""
    way, chosen = drive.true_distance, [last]
    for _ in range(IMAGES - 1):
        before = int(np.searchsorted(way, way[chosen[-1]] - gap, side="right")) - 1
        if before < 0:
            return None
        chosen.append(min(before, chosen[-1] - 1))
    return np.array(chosen[::-1])


def make_clip(
    source: Source, index: np.ndarray, rng: np.random.Generator | None = None, changes: Changes | None = None
) -> Clip:
    """The images `index` of a drive as a clip. rng, changes: random numbers and disturbances for the training."""
    drive, size = source.drive, 1.0
    changes = changes or Changes((0, 0), lens=0)
    lens = changes.lens == 1 or (changes.lens > 0 and rng.random() < changes.lens)
    if lens and rng.random() >= 0.25:
        size = float(np.exp(rng.uniform(np.log(0.6), np.log(1.7))))
    crop = choose_crop(source, rng or np.random.default_rng(0), lens)
    images = np.stack([crop.image(source, i) for i in index])
    depth = np.stack([crop.depth(drive.true_depth(i)) for i in index])
    place = own_way(drive, index, rng if changes.way else None)
    if rng is not None and rng.random() < 0.35:
        images = shaken(images, rng)
    if changes.colours:
        images = other_camera(images, rng)
    attitude, camera, true = drive.attitude[index], drive.camera_in_vehicle, drive.true_camera[index]
    place = place + attitude @ camera[:3, 3]
    up, height = contact.standing_plane(drive, index[-1])

    def tensor(x: np.ndarray) -> Tensor:
        return torch.from_numpy(np.asarray(x, np.float32))

    return Clip(
        name=drive.name,
        images=torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255,
        depth=torch.from_numpy(depth),
        lens=tensor(crop.lens(drive.lens)),
        R=tensor(attitude @ camera[:3, :3]),
        C=tensor(place - place[0]),
        true_R=tensor(true[:, :3, :3]),
        true_C=tensor(true[:, :3, 3] - true[0, :3, 3]),
        up=tensor(up),
        height=height,
    ).scaled(size)


def draw_clip(sources: list[Source], chances: np.ndarray, rng: np.random.Generator, changes: Changes) -> Clip:
    """A random clip for the training. It never touches doubtful places. chances: how likely each drive is."""
    while True:
        source = sources[int(rng.choice(len(sources), p=chances))]
        drive = source.drive
        last = int(rng.integers(30, len(drive)))
        index = images_before(drive, last, rng.uniform(*changes.gaps) * drive.camera_height)
        if index is None or index[-1] - index[0] >= LONGEST or drive.doubtful[index[0] : index[-1] + 1].any():
            continue
        mirror = rng.random() < 0.5
        clip = make_clip(source, index, rng, changes)
        return clip.mirrored() if mirror else clip


def clip_stream(
    sources: list[Source], changes: Changes, first: int, favour: dict[str, float] | None = None, workers: int = 8
) -> Iterator[Clip]:
    """Endless random clips. Threads make them ahead of time.

    first: seed of the first clip, the next ones get the next numbers. So the clips and their order are always the same.
    favour: factors for beginnings of names, such drives are drawn more often.
    """
    chances = np.array([source.chance(favour or {}) for source in sources])

    def make(seed: int) -> Clip:
        return draw_clip(sources, chances / chances.sum(), np.random.default_rng(seed), changes)

    with ThreadPoolExecutor(workers) as pool:
        waiting = deque(pool.submit(make, first + n) for n in range(3 * workers))
        for n in count(first + 3 * workers):
            yield waiting.popleft().result()
            waiting.append(pool.submit(make, n))


def validation_clips(drives: list[Drive], number: int) -> Iterator[tuple[Drive, Clip]]:
    """`number` undisturbed clips of every drive, spread over the whole way."""
    for drive in drives:
        way = drive.true_distance
        ends = np.linspace(0, len(drive) - 1, 3 * number).astype(int)
        ends = ends[(way[ends] > 0.5 * IMAGES + 3) & (way[-1] - way[ends] > 2)]
        for end in ends[np.linspace(0, len(ends) - 1, min(number, len(ends))).astype(int)]:
            index = images_before(drive, int(end), Config.look_back_step * drive.camera_height)
            if index is not None:
                yield drive, make_clip(Source(drive, None), index)


# --------------------------------------------------------------------------------- what the networks need


def earlier_images(clip: Clip, features: Tensor, context: Tensor, t: int, config: Config) -> View:
    """Image t of a clip and the earlier ones along the own path with which the path ruler compares it.

    features, context: of all images of the clip, see rulers.ImageFeatures.
    """
    steps, R, C = [b for b in config.look_back if b <= t], clip.R, clip.C
    old = [t - b for b in steps]
    return View(
        lens=Lens(clip.lens, config.image_size),
        up=clip.up,
        height=clip.height,
        features=features[t],
        context=context[t],
        earlier=features[old],
        turn=R[old].transpose(1, 2) @ R[t],
        way=torch.einsum("tab,ta->tb", R[old], C[t] - C[old]),
        steps=torch.tensor(steps, device=features.device),
    )
