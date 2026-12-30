"""Runs the method over whole drives, one key image after the other, and keeps what comes out."""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import contact, motion
from .drive import HEIGHT, WIDTH, Drive

if TYPE_CHECKING:
    from .stream import Ground, TreadMap
    from .traversability import VehicleSize, Ways

READ_AHEAD = 16  # images that are decoded before they are needed


@dataclass
class Result:
    """What the method has drawn on one drive with n key images."""

    name: str  # of the drive
    keys: np.ndarray  # n, numbers of the key images in the drive
    depth_seen: np.ndarray  # n x 320 x 512, ground that is seen, metres along the optical axis, half precision
    gap: np.ndarray  # n, natural log of the depth of the ground that carries over the depth of the ground that is seen
    size: np.ndarray  # n, natural log of the metres per unit of the trunk
    expected_error: np.ndarray  # n x 2, expected relative error of both depths, 0.02 means 2 %
    share: np.ndarray  # n, share of the weights that were trained off road
    # Only if a vehicle was given:
    log_odds: np.ndarray | None = None  # n x ways x places, that the vehicle cannot stand there
    footprint_seen: np.ndarray | None = None  # n x ways x places, share of the footprint in the newest depth map
    front: np.ndarray | None = None  # places, metres from the camera to the front of the vehicle

    def depth_carries(self, t: int) -> np.ndarray:
        """Depth of the ground that carries the vehicle in key image t, 320 x 512, metres along the optical axis."""
        return self.depth_seen[t].astype(np.float32) * np.exp(self.gap[t])

    def save(self, path: str | Path) -> Path:
        """Writes the result to an .npz file and returns its name. docs/DATA.md explains the fields.

        path: name of the file, or a folder in which the file gets the name of the drive.
        """
        path = Path(path)
        if path.suffix != ".npz":
            path = path / f"{self.name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        seen, carries = np.log(self.expected_error).T
        numbers = dict(lc=self.gap, eS=seen, eC=carries, size=self.size, share=self.share)
        if self.log_odds is not None:
            numbers |= dict(log_odds=self.log_odds, footprint_seen=self.footprint_seen, front=self.front)
        unfinished = path.with_name(path.name + ".part")
        with open(unfinished, "wb") as file:
            np.savez(file, keys=self.keys, D=self.depth_seen, **numbers)
        unfinished.replace(path)  # a file with the right name is always complete
        return path


def images_in_order(drive: Drive, keys: np.ndarray) -> Iterator[np.ndarray]:
    """The key images one after the other, see Drive.image(). The next ones are decoded in the background."""
    waiting: deque = deque()
    with ThreadPoolExecutor(6) as pool:
        for key in keys:
            waiting.append(pool.submit(drive.image, int(key)))
            if len(waiting) > READ_AHEAD:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def draw_ground(
    model: TreadMap, drive: Drive, keys: np.ndarray, vehicle: VehicleSize | None = None, ways: Ways | None = None
) -> Iterator[Ground]:
    """The ground in front of the vehicle at every key image. Nothing that was recorded later is used for it.

    drive: made ready by motion.prepare(). keys: numbers of the key images, see motion.key_images().
    vehicle, ways: the traversability head judges these ways for this vehicle, see TreadMap.step.
    """
    rotations, places = motion.camera_poses(drive, keys)
    contacts = contact.contact_places(drive, keys)
    model.reset()
    for t, image in enumerate(images_in_order(drive, keys)):
        up, height = contact.standing_plane(drive, keys[t])
        touched = contact.touched_places(drive, keys, t, contacts)
        signals = contact.picture_signals(drive, keys, t, image)
        judge = {}
        if vehicle is not None:
            judge = dict(level=contact.level_axes(drive, keys[t]), vehicle=vehicle, ways=ways)
        yield model.step(image, drive.lens, rotations[t], places[t], up, height, touched, signals, **judge)


def run_drive(
    model: TreadMap,
    drive: Drive,
    keys: np.ndarray | None = None,
    progress: bool = False,
    vehicle: VehicleSize | None = None,
    ways: Ways | None = None,
) -> Result:
    """Runs the method over a whole drive.

    drive: made ready by motion.prepare(). If it comes straight from Drive.load(), this is done here first.
    keys: numbers of the key images, by default one after every 0.5 m driven. progress: counts the images on the screen.
    vehicle: size of a vehicle. If it is given, the result also holds the traversability of its ways. ways: by default
    the 13 arcs of the paper.
    """
    drive = motion.prepare(drive) if drive.direction is None else drive
    keys = motion.key_images(drive) if keys is None else np.asarray(keys)
    depth, numbers = np.zeros((len(keys), HEIGHT, WIDTH), np.float16), np.zeros((len(keys), 5), np.float32)
    judged = []
    for t, ground in enumerate(draw_ground(model, drive, keys, vehicle, ways)):
        depth[t] = ground.depth_seen.half().cpu().numpy()
        numbers[t] = ground.gap, ground.size, *ground.expected_error, ground.share
        if vehicle is not None:
            judged.append(ground.traversability)
        if progress:
            end = "\n" if t + 1 == len(keys) else ""
            print(f"\r{drive.name}: image {t + 1} of {len(keys)}", end=end, file=sys.stderr, flush=True)
    result = Result(drive.name, keys, depth, numbers[:, 0], numbers[:, 1], numbers[:, 2:4], numbers[:, 4])
    if judged:
        result.log_odds = np.stack([q.log_odds.cpu().numpy() for q in judged])
        result.footprint_seen = np.stack([q.seen.cpu().numpy() for q in judged])
        result.front = judged[0].front
    return result
