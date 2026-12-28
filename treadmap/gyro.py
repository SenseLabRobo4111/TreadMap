"""Check of the gyroscope by the camera.

A gyroscope with an offset turns the attitude away while the vehicle drives. Two images show the turn between them as
well. For every pair of images about 1 m apart, the matched points give the direction of travel (two angles) and the
turn that is missing in the attitude (three small angles). A filter over the driven distance makes a drift in degrees
per metre from this. The attitude is corrected only while the drift is clearly larger than what a working unit shows.
Everything comes from earlier images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .direction import RAD, ImagePair, pairs_by_end
from .drive import Drive

FEWEST_MATCHES = 15  # a pair of images with fewer matched points is not used here


def right_angles(matrix: np.ndarray) -> np.ndarray:
    """Takes out the small error that a rotation matrix gets after many products."""
    return matrix @ (1.5 * np.eye(3) - 0.5 * matrix.T @ matrix)


@dataclass(frozen=True)
class Gate:
    """When the attitude is corrected."""

    on: float = 0.20  # degrees per metre in pitch and yaw together. The correction starts above this drift
    off: float = 0.10  # and ends below this one
    hold: float = 8.0  # metres for which the drift has to be above `on` before
    matches: float = 25.0  # so many matches have to fit on average. Below 60 % of it, the correction ends


def misfit(
    x: np.ndarray, pair: ImagePair, first: np.ndarray, second: np.ndarray, camera: np.ndarray, driven: float
) -> np.ndarray:
    """How far the two rays of every matched point miss each other (radians).

    x: tangents of the direction of travel, left and up, and the turn that is missing in the second attitude (radians
    about the vehicle axes x, y, z). first, second: attitudes at both images. camera: camera axes to vehicle axes.
    """
    rotation, place = camera[:3, :3], camera[:3, 3]
    second = second @ Rotation.from_rotvec(x[2:]).as_matrix()
    ahead = np.array([1.0, x[0], x[1]])
    ahead /= np.linalg.norm(ahead)
    motion = driven * (0.5 * (first + second) @ ahead) + (second - first) @ place
    motion /= np.linalg.norm(motion)
    a = pair.rays_first @ (first @ rotation).T
    b = pair.rays_second @ (second @ rotation).T
    return np.cross(a, b) @ motion


def solve_turn(
    pair: ImagePair,
    first: np.ndarray,
    second: np.ndarray,
    camera: np.ndarray,
    driven: float,
    start: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Direction of travel and missing turn that fit the matches of one pair, see misfit().

    start: what is expected, with a standard deviation of 3 degrees for the direction and 2 degrees for the turn.
    Returns the five numbers, their covariance and how many matches fit.
    """
    prior = 1 / np.array([3 * RAD, 3 * RAD, 2 * RAD, 2 * RAD, 2 * RAD]) ** 2
    small = 1e-5
    x = start.copy()
    for _ in range(8):
        miss = misfit(x, pair, first, second, camera, driven)
        moved = [misfit(x + step, pair, first, second, camera, driven) for step in np.eye(5) * small]
        slope = (np.stack(moved, 1) - miss[:, None]) / small
        noise = np.clip(1.48 * np.median(np.abs(miss)), 0.0008, 0.02)
        weight = 1 / (1 + (miss / (2 * noise)) ** 2) ** 2
        weighted = (slope * weight[:, None]).T
        square = weighted @ slope / noise**2 + np.diag(prior)
        change = np.linalg.solve(square, -(weighted @ miss / noise**2 + prior * (x - start)))
        x = x + change
        if np.abs(change).max() < 1e-6:
            break
    return x, np.linalg.inv(square), float(weight.sum())


class DriftFilter:
    """Finds the drift of the inertial unit, pair by pair. This is a Kalman filter over the driven distance."""

    CHANGE = 0.03  # how fast the drift changes, degrees per metre per square root of a metre
    USUAL = 0.3  # degrees per metre, spread of the drift before anything is known
    FORGET = 60.0  # metres over which an old drift fades
    HIDDEN = 0.12  # degrees, error of the turn of a pair that its matches do not show
    CARE = 4.0  # factor on the covariance that the matches show
    LARGEST = 3.0  # pairs that are further off than this many standard deviations lose weight
    SHORTEST = 0.3  # metres between both images
    FEWEST_FITTING = 12  # matches that have to fit

    def __init__(self, camera_in_vehicle: np.ndarray, distance: float = 0.0) -> None:
        self.camera = camera_in_vehicle
        self.drift = np.zeros(3)  # degrees per metre about the vehicle axes x, y, z (roll, pitch, yaw)
        self.covariance = np.eye(3) * self.USUAL**2
        self.tangents = np.zeros(2)  # direction of travel, left and up
        self.fitting = 0.0  # matches that fit, running mean over 3 m
        self.distance = distance  # driven at the last pair

    def add(self, pair: ImagePair, first: np.ndarray, second: np.ndarray, driven: float, distance: float) -> None:
        """Takes a pair of images that ends with the newest one.

        first, second: attitudes of the inertial unit at both images, without any correction. driven: metres between
        them. distance: metres driven up to the later one.
        """
        if len(pair.rays_first) < FEWEST_MATCHES or driven < self.SHORTEST:
            return
        since = max(distance - self.distance, 0)
        self.distance = distance
        keep = np.exp(-since / self.FORGET)
        self.drift = self.drift * keep
        growth = self.CHANGE**2 * since + (1 - keep * keep) * self.USUAL**2
        self.covariance = self.covariance * keep * keep + np.eye(3) * growth

        start = np.r_[self.tangents, -self.drift * RAD * driven]
        x, covariance, fitting = solve_turn(pair, first, second, self.camera, driven, start)
        self.fitting += min(1.0, since / 3) * (fitting - self.fitting)
        if fitting < self.FEWEST_FITTING:
            return
        off = -x[2:] / RAD / driven - self.drift
        noise = covariance[2:, 2:] / RAD**2 / driven**2 * self.CARE + np.eye(3) * (self.HIDDEN / driven) ** 2
        surprise = float(off @ np.linalg.solve(self.covariance + noise, off))
        if surprise > self.LARGEST**2:
            noise = noise * (surprise / self.LARGEST**2)
        gain = self.covariance @ np.linalg.inv(self.covariance + noise)
        self.drift = self.drift + gain @ off
        self.covariance = (np.eye(3) - gain) @ self.covariance
        self.tangents = self.tangents + 0.15 * (np.clip(x[:2], -0.15, 0.15) - self.tangents)


class GyroCheck:
    """Takes a clear drift out of the attitude, image by image.

    For every new image, give the pairs that end with it to `found.add()`, then call correct(). The state never grows.
    Without a clear drift, correct() returns the attitudes exactly as they are.
    """

    def __init__(self, camera_in_vehicle: np.ndarray, distance: float = 0.0, gate: Gate = Gate()) -> None:
        self.found = DriftFilter(camera_in_vehicle, distance)
        self.gate = gate
        self.large_since: float | None = None  # driven distance where the drift became large
        self.active = False
        self.corrected = False  # True as soon as something was corrected
        self.last: tuple[np.ndarray, np.ndarray, float] | None = None  # attitude in and out, driven distance

    def correct(self, attitude: np.ndarray, distance: float) -> np.ndarray:
        """Attitude of the newest image without the drift. attitude: from the inertial unit. distance: metres driven."""
        self._watch(distance)
        self.corrected |= self.active
        out = attitude
        if self.corrected and self.last is not None:
            before, out_before, distance_before = self.last
            undo = -self.found.drift * RAD * (distance - distance_before) * self.active
            out = right_angles(out_before @ (before.T @ attitude) @ Rotation.from_rotvec(undo).as_matrix())
        self.last = attitude, out, distance
        return out

    def _watch(self, distance: float) -> None:
        """Opens or closes the gate."""
        gate, fitting, size = self.gate, self.found.fitting, np.linalg.norm(self.found.drift[1:])
        if self.active:
            if size < gate.off or fitting < 0.6 * gate.matches:
                self.active, self.large_since = False, None
        elif size > gate.on and fitting > gate.matches:
            self.large_since = distance if self.large_since is None else self.large_since
            self.active = distance - self.large_since >= gate.hold
        else:
            self.large_since = None


def check_attitude(drive: Drive, pairs: list[ImagePair]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs the check over a whole drive, image by image. pairs: result of direction.match_drive().

    Returns the attitudes to use (n x 3 x 3), where they were corrected (n, bool) and the drift that was found
    (n x 3, degrees per metre about the vehicle axes x, y, z).
    """
    check, ending = GyroCheck(drive.camera_in_vehicle, drive.distance[0]), pairs_by_end(pairs)
    attitude, active, drift = drive.attitude.copy(), np.zeros(len(drive), bool), np.zeros((len(drive), 3))
    for i, distance in enumerate(drive.distance):
        for pair in ending.get(i, []):
            driven = distance - drive.distance[pair.first]
            check.found.add(pair, drive.attitude[pair.first], drive.attitude[i], driven, distance)
        attitude[i] = check.correct(drive.attitude[i], distance)
        active[i], drift[i] = check.active, check.found.drift
    return attitude, active, drift
