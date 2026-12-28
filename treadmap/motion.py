"""Own motion of the vehicle: mounting angle, size of the wheels, own path along the direction of travel, key images.

prepare() does everything that a drive needs before the method can use it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .direction import match_drive, solve_direction
from .drive import Drive
from .gyro import FEWEST_MATCHES, check_attitude, right_angles

LARGEST_DIRECTION = 8.0  # degrees up or left, larger angles are cut
LARGEST_DIRECTION_LEGS = 20.0  # the same for a walking robot


def with_mounting(drive: Drive) -> Drive:
    """Turns the vehicle axes so that x and y lie in the plane of the wheels, and corrects the size of the wheels."""
    angle = np.radians(drive.mounting_angle)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])  # from the axes of the file to the new ones
    camera = drive.camera_in_vehicle.copy()
    camera[:3] = turn @ camera[:3]
    return replace(
        drive,
        camera_in_vehicle=camera,
        attitude=drive.attitude @ turn.T,
        true_attitude=None if drive.true_attitude is None else drive.true_attitude @ turn.T,
        path=drive.path / drive.wheel_scale,
        distance=drive.distance / drive.wheel_scale,
        mounting_angle=0.0,
        wheel_scale=1.0,
    )


def driven_steps(drive: Drive) -> tuple[np.ndarray, np.ndarray]:
    """Motion from every image to the next one: mean attitude (n-1 x 3 x 3) and the step in vehicle axes (n-1 x 3)."""
    mean = 0.5 * (drive.attitude[1:] + drive.attitude[:-1])
    return mean, np.einsum("nji,nj->ni", mean, np.diff(drive.path, axis=0))


def joined_steps(start: np.ndarray, mean: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Path (n x 3) from steps in vehicle axes and the mean attitudes during them."""
    return start + np.r_[np.zeros((1, 3)), np.cumsum(np.einsum("nij,nj->ni", mean, steps), axis=0)]


def with_attitude(drive: Drive, attitude: np.ndarray) -> Drive:
    """The same steps of the wheels, driven with other attitudes (n x 3 x 3)."""
    before = 0.5 * (drive.attitude[1:] + drive.attitude[:-1])
    after = 0.5 * (attitude[1:] + attitude[:-1])
    steps = np.linalg.solve(before, np.diff(drive.path, axis=0)[..., None])[..., 0]
    return replace(drive, attitude=attitude, path=joined_steps(drive.path[0], after, steps))


def with_gyroscope_offset(drive: Drive, offset: float) -> Drive:
    """A fault for experiments: the attitude turns away while the vehicle drives.

    Every turn between two images gets `offset` degrees per metre too much to the left and half of it in pitch. Takes
    a drive after with_mounting() and returns one that prepare() can take. Results have to be judged with the drive
    without the fault, because prepare() compares the true motion with the own one.
    """
    driven = np.diff(drive.distance)
    own = Rotation.from_matrix(drive.attitude)
    error = Rotation.from_euler("zy", np.stack([driven, 0.5 * driven], 1) * offset, degrees=True)
    turns = (own[:-1].inv() * own[1:] * error).as_matrix()
    attitude = drive.attitude.copy()
    for i, turn in enumerate(turns):
        attitude[i + 1] = right_angles(attitude[i] @ turn)
    _, steps = driven_steps(drive)
    mean = 0.5 * (attitude[1:] + attitude[:-1])
    return replace(drive, attitude=attitude, path=joined_steps(drive.path[0], mean, steps))


def along_direction(drive: Drive, direction: np.ndarray) -> Drive:
    """Own path along the direction of travel instead of the long axis of the vehicle.

    direction: n x 2, degrees up and left in vehicle axes. The step to an image uses the direction at this image.
    """
    mean, steps = driven_steps(drive)
    length = np.linalg.norm(steps, axis=1) * np.sign(steps[:, 0] + 1e-12)  # negative when the vehicle goes backwards
    up, left = np.radians(direction[1:]).T
    ahead = np.stack([np.cos(up) * np.cos(left), np.sin(left), np.sin(up) * np.cos(left)], 1)
    path = joined_steps(drive.path[0], mean, ahead * length[:, None])
    return replace(drive, path=path, direction=direction)


def direction_of_path(attitude: np.ndarray, path: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Direction of travel that a measured path shows, n x 2, degrees up and left in vehicle axes.

    Every value is the median over the last 8 m, from steps of 1 m. The legs of a walking robot measure such a path.
    With the true path, this is the truth for the direction that the camera finds.
    """
    n = len(path)
    start = np.searchsorted(distance, distance - 1.0, side="right") - 1
    later = np.flatnonzero(start >= 0)
    start = start[later]
    step = np.einsum("nji,nj->ni", 0.5 * (attitude[start] + attitude[later]), path[later] - path[start])
    forward = (step[:, 0] > 0.5) & (np.abs(step[:, 1]) < 0.5 * step[:, 0])
    angles = np.degrees(np.arctan2(step[:, [2, 1]], step[:, :1]))
    single = np.full((n, 2), np.nan)
    single[later] = np.where(forward[:, None], angles, np.nan)

    out = np.zeros((n, 2))
    oldest = np.searchsorted(distance, distance - 8.0)
    for i in range(n):
        last = single[oldest[i] : i + 1 : 2]
        last = last[np.isfinite(last[:, 0])]
        if len(last) > 2:
            out[i] = np.median(last, 0)
        elif i:
            out[i] = out[i - 1]
    return out


def doubtful_truth(drive: Drive) -> np.ndarray:
    """Images where the true motion from the lidar cannot be trusted, n, bool.

    Over ten images, its turn differs from the inertial unit by more than 4 degrees, or its length differs by more
    than 15 % from the wheels and from the satellites, or it moves while the satellites and the wheels stand still.
    A difference to the wheels alone is real slip and stays. Without satellite positions, only the turn is checked.
    For a walking robot, the truth has to agree with the legs within 12 cm. Needs a drive after with_mounting().
    """
    n = len(drive)
    i = np.arange(n - 1)
    j = np.minimum(i + 10, n - 1)

    def length(path: np.ndarray) -> np.ndarray:
        return np.linalg.norm(path[j] - path[i], axis=1)

    def differ(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.abs(np.log(np.maximum(a, 1e-3) / np.maximum(b, 1e-3))) > 0.15

    if drive.legs:
        true_step = np.einsum("nji,nj->ni", drive.true_attitude[i], drive.true_path[j] - drive.true_path[i])
        own_step = np.einsum("nji,nj->ni", drive.attitude[i], drive.path[j] - drive.path[i])
        wrong = np.linalg.norm(true_step - own_step, axis=1) > 0.12
    else:
        true, own, satellites = length(drive.true_path), length(drive.path), length(drive.satellite_path)
        moves = own > 0.4
        scale = np.median(true[moves] / own[moves]) if moves.sum() > 20 else 1.0
        scale = scale if 0.85 < scale < 1.15 else 1.0
        true_turn = np.einsum("nji,njk->nik", drive.true_attitude[i], drive.true_attitude[j])
        own_turn = np.einsum("nji,njk->nik", drive.attitude[i], drive.attitude[j])
        cosine = (np.einsum("nij,nij->n", true_turn, own_turn) - 1) / 2
        wrong = moves & differ(true, own * scale) & differ(true, satellites)
        wrong |= ~moves & (true > 0.6) & (satellites < 0.4)
        wrong |= np.degrees(np.arccos(np.clip(cosine, -1, 1))) > 4
    out = drive.doubtful.copy()
    for k in np.flatnonzero(wrong):
        out[i[k] : j[k] + 1] = True
    return out


def prepare(drive: Drive, direction: np.ndarray | None = None, check_gyroscope: bool | None = None) -> Drive:
    """Makes a drive from Drive.load() ready: mounting angle, wheels, direction of travel, own path.

    direction: direction of travel that was solved before (n x 2, degrees up and left, for the axes after
    with_mounting()). None: it is solved from the images, which takes up to a minute for a long drive.
    check_gyroscope: compares the inertial unit with the images and takes out a drift (gyro.py). From the first
    corrected image on, the direction is solved again. None: the check is made if the direction is not given.
    The legs of a walking robot measure the whole motion. Its path stays as it is, and no images are needed.
    """
    drive = with_mounting(drive)
    if drive.true_path is not None:
        doubtful = doubtful_truth(drive)
        following = np.r_[np.flatnonzero(doubtful), len(drive)]
        next_doubtful = following[np.searchsorted(following, np.arange(len(drive)))]
        drive = replace(drive, doubtful=doubtful, next_doubtful=next_doubtful)
    if drive.legs:
        angles = direction_of_path(drive.attitude, drive.path, drive.distance)
        return replace(drive, direction=np.clip(angles, -LARGEST_DIRECTION_LEGS, LARGEST_DIRECTION_LEGS))
    check_gyroscope = direction is None if check_gyroscope is None else check_gyroscope
    pairs = match_drive(drive) if check_gyroscope or direction is None else []
    direction = solve_direction(drive, pairs) if direction is None else direction
    if check_gyroscope:
        attitude, corrected, _ = check_attitude(drive, pairs)
        if corrected.any():
            first = int(corrected.argmax())  # nothing before this image changes
            drive = with_attitude(drive, attitude)
            pairs = [pair for pair in pairs if len(pair.rays_first) >= FEWEST_MATCHES]
            direction = np.r_[direction[:first], solve_direction(drive, pairs)[first:]]
    return along_direction(drive, np.clip(direction, -LARGEST_DIRECTION, LARGEST_DIRECTION))


def key_images(drive: Drive, spacing: float = 0.5) -> np.ndarray:
    """Numbers of the images that the method uses: the first one, then one after every `spacing` metres driven."""
    keys = [0]
    for i, distance in enumerate(drive.distance):
        if distance - drive.distance[keys[-1]] >= spacing:
            keys.append(i)
    return np.array(keys)


def camera_poses(drive: Drive, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cameras on the own path: matrices that turn camera axes into the fixed axes (m x 3 x 3) and places (m x 3)."""
    attitude, camera = drive.attitude[images], drive.camera_in_vehicle
    return attitude @ camera[:3, :3], drive.path[images] + attitude @ camera[:3, 3]
