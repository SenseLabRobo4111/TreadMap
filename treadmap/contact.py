"""What the vehicle feels: places that a wheel has touched, the plane it stands on, what is level, and how steadily it
drives.

All functions take a drive that motion.prepare() has made ready.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from .drive import HEIGHT, WIDTH, Drive

NEAREST, FARTHEST = 1.3, 9.5  # depth of a touched place in an image, in camera heights
FIRST_AFTER, LAST_AFTER = 1.0, 11.0  # way between the image and the contact, in camera heights


def contact_places(drive: Drive, keys: np.ndarray) -> list[np.ndarray]:
    """Places that a wheel touches after each key image, and where they lie in this image.

    The own path is known up to now only. touched_places() therefore picks the places that the wheels have reached.

    keys: numbers of the key images. Returns one array per key image with a row for each place: distance driven when
    the wheel gets there (m), x and y in the image (-1 to 1, right and down), natural logarithm of the depth (m).
    """
    height, lens = drive.camera_height, drive.lens
    wheels = np.array([[0, side, -drive.origin_height] for side in (-drive.half_track, drive.half_track)])
    rotation, place = drive.camera_in_vehicle[:3, :3], drive.camera_in_vehicle[:3, 3]
    out = []
    for key in keys:
        driven = drive.distance[key]
        later = (drive.distance > driven + FIRST_AFTER * height) & (drive.distance < driven + LAST_AFTER * height)
        later = np.flatnonzero(later)
        later = later[later > key]
        if not len(later):
            out.append(np.zeros((0, 4)))
            continue
        contacts = drive.path[later][:, None] + np.einsum("nij,kj->nki", drive.attitude[later], wheels)
        camera = drive.path[key] + drive.attitude[key] @ place
        seen = (contacts.reshape(-1, 3) - camera) @ (drive.attitude[key] @ rotation)
        depth = seen[:, 2]
        safe = np.maximum(depth, 0.1)
        x = lens[0, 0] * seen[:, 0] / safe + lens[0, 2]
        y = lens[1, 1] * seen[:, 1] / safe + lens[1, 2]
        ok = (depth > NEAREST * height) & (depth < FARTHEST * height)
        ok &= (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        reached = np.repeat(drive.distance[later], 2)
        columns = (reached[ok], x[ok] / (WIDTH / 2) - 1, y[ok] / (HEIGHT / 2) - 1, np.log(depth[ok]))
        out.append(np.stack(columns, 1))
    return out


def touched_places(
    drive: Drive, keys: np.ndarray, t: int, places: list[np.ndarray], limit: int = 96
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places that a wheel has touched by the time of key image t, as the last 13 key images before it saw them.

    places: result of contact_places(). If there are more than `limit`, a random choice is made, always the same one.
    With fewer than four, nothing is returned.
    Returns three arrays with one entry for each place: how many key images back it was seen, x and y in that image
    (-1 to 1, right and down) and the natural logarithm of its depth there (m).
    """
    driven = drive.distance[keys[t]]
    back, rows = [np.zeros(0, int)], [np.zeros((0, 4))]
    for earlier in range(max(0, t - Config.touched_images), t):
        touched = places[earlier][places[earlier][:, 0] <= driven]
        back.append(np.full(len(touched), t - earlier))
        rows.append(touched)
    back, rows = np.concatenate(back), np.concatenate(rows)
    if len(back) < Config.touched_min:
        back, rows = back[:0], rows[:0]
    if len(back) > limit:
        chosen = np.random.default_rng(t).choice(len(back), limit, False)
        back, rows = back[chosen], rows[chosen]
    return back, rows[:, 1:3].astype(np.float32), rows[:, 3].astype(np.float32)


def standing_plane(drive: Drive, i: int) -> tuple[np.ndarray, float]:
    """Plane through the points where the wheels stand in image i, along the direction of travel.

    Returns its normal in camera axes (length one, away from the ground) and the height of the camera over it (m).
    """
    climb = np.radians(drive.direction[i, 0])
    normal = np.array([-np.sin(climb), 0, np.cos(climb)])  # in vehicle axes
    above_contact = drive.camera_in_vehicle[:3, 3] + np.array([0, 0, drive.origin_height])
    return drive.camera_in_vehicle[:3, :3].T @ normal, float(normal @ above_contact)


def level_axes(drive: Drive, i: int) -> np.ndarray:
    """From the axes of the camera in image i to level axes (4 x 4), for the traversability head.

    Level axes: x ahead, y to the left, z up against gravity. The origin lies on the ground below the camera.
    """
    up = drive.attitude[i, 2] / np.linalg.norm(drive.attitude[i, 2])
    ahead = np.array([1.0, 0, 0]) - up[0] * up
    ahead /= np.linalg.norm(ahead)
    level, camera = np.eye(4), np.eye(4)
    level[:3, :3] = np.stack([ahead, np.cross(up, ahead), up])
    level[:3, 3] = -level[:3, :3] @ np.array([drive.camera_in_vehicle[0, 3], 0, -drive.origin_height])
    camera[:3] = drive.camera_in_vehicle[:3]
    return level @ camera


def picture_signals(drive: Drive, keys: np.ndarray, t: int, image: np.ndarray) -> np.ndarray:
    """Four numbers of about one that tell how far the readings at key image t can be trusted.

    image: the key image itself, HEIGHT x WIDTH x 3. Returns the turn since the last key image (20 degrees per metre
    are 1), the direction of travel up and left (4 degrees are 1) and the sharpness of the image.
    """
    before, now = int(keys[max(0, t - 1)]), int(keys[t])
    cosine = (np.trace(drive.attitude[before].T @ drive.attitude[now]) - 1) / 2
    turn = np.degrees(np.arccos(np.clip(cosine, -1, 1))) / max(0.1, drive.distance[now] - drive.distance[before])
    up, left = np.clip(drive.direction[now] / 4, -3, 3)
    edges = cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
    sharpness = np.log(1 + edges.var()) / 6 - 1
    return np.array([min(turn, 60.0) / 20, up, left, sharpness], np.float32)
