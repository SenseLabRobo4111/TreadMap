"""What TreadMap needs besides the image: direction of travel, check of the gyroscope, touched places, standing plane.

These are the steps of treadmap.motion.prepare() and treadmap.pipeline.draw_ground() of the released program, image by
image instead of over a whole recording. All parts of the calculation come from the package treadmap itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KEPT_KEYS = 14  # key images whose places can still be touched


def import_treadmap(folder: str | Path) -> None:
    """Makes the package treadmap (version 1.1) known. Its parts used here need neither torch nor a card."""
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


class Travel:
    """Takes every kept image (one per 0.05 m) with the own path, and gives the inputs of TreadMap.step()."""

    LARGEST = 8.0  # degrees, larger directions of travel are cut

    def __init__(self, lens: np.ndarray, camera: np.ndarray, half_track: float):
        """lens: 3 x 3 of the finished images. camera: 4 x 4, camera axes to vehicle axes, origin on the ground."""
        from treadmap import contact, direction, gyro
        from treadmap.drive import Drive

        self.contact, self.direction, self.gyro, self.Drive = contact, direction, gyro, Drive
        self.lens, self.camera, self.half_track = lens, camera, half_track
        self.finder = direction.PairFinder()
        self.plain, self.checked = direction.DirectionFilter(), direction.DirectionFilter()
        self.check = gyro.GyroCheck(camera)
        self.found: dict[int, tuple] = {}  # points of the images that wait for a partner
        self.raw_attitude: list[np.ndarray] = []
        self.raw_place: list[np.ndarray] = []
        self.attitude: list[np.ndarray] = []  # after the check of the gyroscope
        self.place: list[np.ndarray] = []  # along the direction of travel
        self.distance: list[float] = []
        self.angles: list[np.ndarray] = []
        self.keys: list[int] = []

    def add(self, image, attitude: np.ndarray, place: np.ndarray) -> int:
        """The next kept image with attitude and place of the robot on its own path. Returns its number.

        image: a function that gives the finished image. It is only called when the image is needed.
        """
        n, d = len(self.distance), self.direction
        step = place - self.raw_place[-1] if n else np.zeros(3)
        self.raw_attitude.append(attitude)
        self.raw_place.append(place)
        self.distance.append(self.distance[-1] + float(np.linalg.norm(step)) if n else 0.0)
        waiting = len(self.finder.waiting)
        firsts = self.finder.add(n, self.distance[n])
        if firsts or not waiting or self.finder.waiting[-1][0] == n:
            self.found[n] = d.find_points(image())
        pairs = []
        for first in firsts:
            rays = d.match_points(self.found[first], self.found[n], self.lens)
            if rays is not None:
                pairs.append(d.ImagePair(first, n, *rays))
        oldest = self.finder.waiting[0][0] if self.finder.waiting else n
        self.found = {i: p for i, p in self.found.items() if i >= oldest}

        for pair in pairs:
            driven = self.distance[n] - self.distance[pair.first]
            self.plain.add(self.equations(pair, self.raw_attitude, driven), self.distance[n])
            self.check.found.add(pair, self.raw_attitude[pair.first], attitude, driven, self.distance[n])
        self.attitude.append(self.check.correct(attitude, self.distance[n]))
        for pair in pairs:  # the same with the corrected attitudes, in case the gyroscope has to be corrected
            if len(pair.rays_first) >= self.gyro.FEWEST_MATCHES:
                driven = self.distance[n] - self.distance[pair.first]
                self.checked.add(self.equations(pair, self.attitude, driven), self.distance[n])
        state = self.checked if self.check.corrected else self.plain
        self.angles.append(np.clip(state.angles, -self.LARGEST, self.LARGEST))
        self.place.append(self.along(step) if n else place.copy())
        return n

    def equations(self, pair, attitudes: list, driven: float) -> np.ndarray:
        return self.direction.pair_equations(pair, attitudes[pair.first], attitudes[pair.second], self.camera, driven)

    def along(self, step: np.ndarray) -> np.ndarray:
        """Place on the path along the direction of travel."""
        raw = 0.5 * (self.raw_attitude[-1] + self.raw_attitude[-2])
        mean = 0.5 * (self.attitude[-1] + self.attitude[-2])
        if self.check.corrected:
            own = mean.T @ (mean @ np.linalg.solve(raw, step))
        else:
            own = mean.T @ step
        length = np.linalg.norm(own) * np.sign(own[0] + 1e-12)
        up, left = np.radians(self.angles[-1])
        ahead = np.array([np.cos(up) * np.cos(left), np.sin(left), np.sin(up) * np.cos(left)])
        return self.place[-1] + mean @ (ahead * length)

    def key(self, n: int, image: np.ndarray) -> dict:
        """Image n becomes a key image: all inputs of TreadMap.step() besides the lens."""
        self.keys.append(n)
        first = self.keys[max(0, len(self.keys) - KEPT_KEYS)]
        part = slice(first, n + 1)  # older images are not needed any more
        drive = self.Drive(
            name="", times=np.zeros(n + 1 - first), lens=self.lens, camera_in_vehicle=self.camera, origin_height=0.0,
            half_track=self.half_track, mounting_angle=0.0, wheel_scale=1.0, legs=False,
            attitude=np.array(self.attitude[part]), path=np.array(self.place[part]),
            distance=np.array(self.distance[part]), jpeg=np.zeros(0, np.uint8), jpeg_start=np.zeros(1, int),
            direction=np.array(self.angles[part]),
        )  # fmt: skip
        keys = np.array([k - first for k in self.keys if k >= first])
        t, i = len(self.keys) - 1, n - first
        empty = [np.zeros((0, 4))] * (t + 1 - len(keys))
        places = empty + self.contact.contact_places(drive, keys)
        every = np.r_[np.zeros(t + 1 - len(keys), int), keys]
        up, height = self.contact.standing_plane(drive, i)
        turn = drive.attitude[i]
        return dict(
            R=turn @ self.camera[:3, :3],
            C=drive.path[i] + turn @ self.camera[:3, 3],
            up=up,
            height=height,
            touched=self.contact.touched_places(drive, every, t, places),
            signals=self.contact.picture_signals(drive, every, t, image),
            level=self.contact.level_axes(drive, i),
        )
