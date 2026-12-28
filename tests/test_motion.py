"""Tests of the drive file, the own motion and the contact with the ground.

Most of them use a small drive that is drawn here: a vehicle on a flat, patterned ground that rides nose up and drifts
to the left. The last test compares three real drives with numbers of the research code. It needs their files in the
folder drives/ (see docs/DATA.md) and is skipped without them.
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from treadmap import contact, direction, gyro, motion
from treadmap.data_sets import vehicle_of
from treadmap.drive import HEIGHT, WIDTH, Drive, map_array

DRIVES = Path("drives")  # prepared drives, seen from the folder in which pytest is started
LENS = np.array([[380.0, 0, 256], [0, 380.0, 150], [0, 0, 1]])
ORIGIN_HEIGHT, HALF_TRACK, STEP = 0.4, 0.3, 0.2  # metres
UP, LEFT = -3.0, 1.5  # direction of travel in vehicle axes, degrees


def camera_pose() -> np.ndarray:
    """Camera 0.9 m over the ground, looking forward and 10 degrees down."""
    pose = np.eye(4)
    s, c = np.sin(np.radians(10)), np.cos(np.radians(10))
    pose[:3, :3] = np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]])
    pose[:3, 3] = [0.5, 0.05, 0.5]
    return pose


def ahead(up: float, left: float) -> np.ndarray:
    up, left = np.radians([up, left])
    return np.array([np.cos(up) * np.cos(left), np.sin(left), np.sin(up) * np.cos(left)])


def true_motion(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Attitudes and places of a vehicle that drives a curve on level ground and does not go where it points."""
    turn = Rotation.from_euler("z", 2.0 * STEP * np.arange(n)[:, None], degrees=True)
    attitude = (turn * Rotation.from_euler("y", UP, degrees=True)).as_matrix()
    steps = STEP * 0.5 * (attitude[1:] + attitude[:-1]) @ ahead(UP, LEFT)
    return attitude, np.r_[np.zeros((1, 3)), np.cumsum(steps, axis=0)]


def ground_pattern() -> np.ndarray:
    """Pattern of 15 x 15 m with coarse and fine structure, 1 cm per pixel."""
    noise = np.random.default_rng(0)
    layers = [cv2.GaussianBlur(noise.random((1500, 1500)), (0, 0), size) for size in (2, 5, 15)]
    pattern = sum(cv2.normalize(layer, None, 0, 1, cv2.NORM_MINMAX) for layer in layers)
    return cv2.normalize(pattern, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def draw_image(texture: np.ndarray, attitude: np.ndarray, place: np.ndarray) -> np.ndarray:
    """What the camera sees of a flat ground with a pattern of 1 cm per pixel."""
    pose = camera_pose()
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    rays = np.stack([(u - LENS[0, 2]) / LENS[0, 0], (v - LENS[1, 2]) / LENS[1, 1], np.ones_like(u)], -1)
    rays = rays @ (attitude @ pose[:3, :3]).T
    camera = place + attitude @ pose[:3, 3]
    way = (camera[2] + ORIGIN_HEIGHT) / np.maximum(-rays[..., 2], 1e-3)
    ground = 100 * (camera + way[..., None] * rays)[..., :2] % (len(texture) - 1)
    image = cv2.remap(texture, *np.moveaxis(ground, -1, 0).astype(np.float32), cv2.INTER_LINEAR)
    return cv2.merge([np.where(way < 15, image, 200).astype(np.uint8)] * 3)


def write_drive(path: Path, n: int, images: bool = False, **more) -> Path:
    """Writes the file of a drive of n images."""
    attitude, place = true_motion(n)
    texture = ground_pattern()
    pictures = [draw_image(texture, *pose) if images else texture[:HEIGHT, :WIDTH] for pose in zip(attitude, place)]
    jpeg = [cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel() for picture in pictures]
    wheels = STEP * 0.5 * (attitude[1:] + attitude[:-1]) @ np.array([1.0, 0, 0])  # they know nothing of the direction
    data = dict(
        J=np.concatenate(jpeg),
        Jo=np.r_[0, np.cumsum([len(x) for x in jpeg])],
        Si=np.tile(np.array([5, WIDTH + 7], np.uint32), n),
        Sd=np.tile(np.array([2.5, 4.0], np.float16), n),
        So=2 * np.arange(n + 1),
        K=LENS,
        Tc=camera_pose(),
        t=0.2 * np.arange(n),
        Rv=attitude,
        pv=np.r_[np.zeros((1, 3)), np.cumsum(wheels, axis=0)],
        Rb=attitude,
        pg=place,
        top=ORIGIN_HEIGHT,
        track=HALF_TRACK,
        mounting_angle=0.0,
        wheel_scale=1.0,
    )
    np.savez(path, **{key: value for key, value in (data | more).items() if value is not None})
    return path


@pytest.fixture(scope="module")
def drawn(tmp_path_factory) -> Drive:
    """A drive of 14 m with images."""
    return Drive.load(write_drive(tmp_path_factory.mktemp("drives") / "drawn.npz", 71, images=True))


@pytest.fixture(scope="module")
def ready(drawn) -> Drive:
    return motion.prepare(drawn, np.tile([UP, LEFT], (len(drawn), 1)))


# --------------------------------------------------------------------------------------------------- the drive file


def test_file_is_read(drawn):
    assert len(drawn) == 71 and drawn.name == "drawn"
    np.testing.assert_allclose(drawn.true_camera[0, :3, 3], drawn.attitude[0] @ [0.5, 0.05, 0.5])
    assert drawn.image(3).shape == (HEIGHT, WIDTH, 3) and drawn.image(3).dtype == np.uint8
    depth = drawn.true_depth(10)
    assert depth.shape == (HEIGHT, WIDTH) and np.count_nonzero(depth) == 2
    assert depth[0, 5] == 2.5 and depth[1, 7] == 4.0
    assert drawn.camera_height == pytest.approx(0.9)
    assert drawn.distance[-1] == pytest.approx(70 * STEP, rel=1e-3)


def test_compressed_file_and_file_without_lidar(tmp_path):
    path = write_drive(tmp_path / "own.npz", 4, Si=None, Sd=None, So=None, Rb=None, pg=None)
    with np.load(path) as data:
        np.savez_compressed(tmp_path / "small.npz", **data)
        assert (map_array(tmp_path / "small.npz", "J") == map_array(path, "J")).all()
    drive = Drive.load(tmp_path / "small.npz")
    assert drive.true_path is None and drive.image(2).shape == (HEIGHT, WIDTH, 3)
    assert motion.prepare(drive, np.zeros((4, 2))).true_path is None


def test_arrays_are_read_in_the_order_in_which_they_were_stored(tmp_path):
    """numpy stores a transposed array column by column."""
    depth = np.random.default_rng(0).random((4, 5, 3)).astype(np.float16)
    np.savez(tmp_path / "result.npz", rows=depth, columns=np.asfortranarray(depth), turned=depth.T, none=depth[:0])
    for name in ("rows", "columns"):
        np.testing.assert_array_equal(map_array(tmp_path / "result.npz", name), depth)
        np.testing.assert_array_equal(map_array(tmp_path / "result.npz", name)[2], depth[2])
    np.testing.assert_array_equal(map_array(tmp_path / "result.npz", "turned"), depth.T)
    assert map_array(tmp_path / "result.npz", "none").shape == (0, 5, 3)


def test_missing_field_is_named(tmp_path):
    with pytest.raises(ValueError, match="Rv"):
        Drive.load(write_drive(tmp_path / "broken.npz", 3, Rv=None))
    with pytest.raises(ValueError, match="track"):
        Drive.load(write_drive(tmp_path / "broken.npz", 3, track=None))


def test_numbers_of_the_vehicles(tmp_path):
    assert vehicle_of("green_2025-01-30-14-45").origin_height == 1.190  # on tracks
    assert vehicle_of("green_2025-06-26-11-20").origin_height == 1.097  # on wheels
    assert vehicle_of("go_s_a").mounting_angle == 0.47 and vehicle_of("go_a").mounting_angle == -0.48
    assert vehicle_of("my_drive").wheel_scale == 1.0
    old = Drive.load(write_drive(tmp_path / "tail_x.npz", 3, mounting_angle=None, wheel_scale=None))
    assert (old.origin_height, old.wheel_scale, old.half_track) == (-0.109, 1.047, HALF_TRACK)
    own = Drive.load(write_drive(tmp_path / "tail_x.npz", 3, mounting_angle=0.2))  # what the file states counts
    assert (own.origin_height, own.mounting_angle) == (ORIGIN_HEIGHT, 0.2)


# ------------------------------------------------------------------------------------------------------- own motion


def test_mounting_angle_and_wheel_scale(drawn):
    """On a flat road, a vehicle with a mounting angle of 2 degrees goes 2 degrees up in its old axes."""
    steps = STEP * drawn.attitude[:-1] @ ahead(2.0, 0)
    path = np.r_[np.zeros((1, 3)), np.cumsum(steps, axis=0)] * 1.1
    drive = replace(drawn, path=path, distance=motion.driven_steps(drawn)[0][:, 0, 0].cumsum(), mounting_angle=2.0)
    level = motion.with_mounting(replace(drive, wheel_scale=1.1))
    forward = np.einsum("nji,nj->ni", level.attitude[:-1], np.diff(level.path, axis=0))
    np.testing.assert_allclose(forward, np.tile([STEP, 0, 0], (70, 1)), atol=1e-12)
    np.testing.assert_allclose(level.distance, drive.distance / 1.1)
    again = motion.with_mounting(level)
    np.testing.assert_array_equal(again.camera_in_vehicle, level.camera_in_vehicle)
    np.testing.assert_array_equal(again.path, level.path)


def test_own_path_follows_the_direction(drawn, ready):
    np.testing.assert_allclose(ready.path, drawn.true_path, atol=2e-4)
    assert np.abs(drawn.path - drawn.true_path).max() > 0.7  # what the wheels and the inertial unit say alone
    found = motion.direction_of_path(ready.attitude, ready.path, ready.distance)
    np.testing.assert_allclose(found[10:], np.tile([UP, LEFT], (61, 1)), atol=0.05)


def test_backwards(drawn):
    back = motion.along_direction(replace(drawn, path=-drawn.path), np.tile([UP, LEFT], (len(drawn), 1)))
    np.testing.assert_allclose(back.path, -drawn.true_path, atol=2e-4)


def test_key_images(ready):
    keys = motion.key_images(ready)
    assert keys[0] == 0
    np.testing.assert_allclose(np.diff(ready.distance[keys]), 0.6, atol=1e-3)


def test_pairs_of_images_come_from_the_past(drawn):
    finder = direction.PairFinder()
    for i, distance in enumerate(drawn.distance):
        for first in finder.add(i, distance):
            assert 0.95 <= distance - drawn.distance[first] < 1.6
        assert len(finder.waiting) < 5
    standing = direction.PairFinder()
    assert not any(standing.add(i, 0.0) for i in range(50)) and len(standing.waiting) == 1


def test_direction_from_images(drawn):
    pairs = direction.match_drive(drawn)
    assert len(pairs) > 20 and np.median([len(pair.rays_first) for pair in pairs]) > 60
    single = direction.single_directions(drawn, pairs)
    np.testing.assert_allclose(np.median(single, 0), [UP, LEFT], atol=0.15)
    found = direction.solve_direction(drawn, pairs)
    np.testing.assert_allclose(found[-1], [UP, LEFT], atol=0.4)  # still pulled a little towards straight ahead
    half = replace(drawn, times=drawn.times[:40])  # later images change nothing
    np.testing.assert_array_equal(direction.solve_direction(half, [p for p in pairs if p.second < 40]), found[:40])


# -------------------------------------------------------------------------------------------- check of the gyroscope


def pairs_from_points(drive: Drive) -> list[direction.ImagePair]:
    """Pairs of images with 80 points on and above the ground, seen with an error of 0.3 pixels."""
    noise, finder, out = np.random.default_rng(1), direction.PairFinder(), []
    camera = drive.camera_in_vehicle
    for second in range(len(drive)):
        for first in finder.add(second, drive.distance[second]):
            points = noise.uniform([2, -3, -ORIGIN_HEIGHT], [9, 3, 0.6], (80, 3))
            points = points @ drive.true_attitude[first].T + drive.true_path[first]
            rays = []
            for i in (first, second):
                seen = (points - drive.true_path[i]) @ drive.true_attitude[i] - camera[:3, 3]
                seen = seen @ camera[:3, :3]
                seen = seen / seen[:, 2:] + noise.normal(0, 0.3 / LENS[0, 0], (80, 3)) * [1, 1, 0]
                rays.append(seen / np.linalg.norm(seen, axis=1)[:, None])
            out.append(direction.ImagePair(first, second, *rays))
    return out


def error_over_3_m(drive: Drive, attitude: np.ndarray) -> np.ndarray:
    """Error of the turn over 15 images, degrees."""
    own, true = Rotation.from_matrix(attitude), Rotation.from_matrix(drive.true_attitude)
    return np.degrees(((own[:-15].inv() * own[15:]).inv() * (true[:-15].inv() * true[15:])).magnitude())


def test_gyroscope_with_an_offset_is_corrected(tmp_path):
    drive = Drive.load(write_drive(tmp_path / "long.npz", 201))
    pairs = pairs_from_points(drive)
    attitude, corrected, drift = gyro.check_attitude(drive, pairs)
    assert not corrected.any()
    np.testing.assert_array_equal(attitude, drive.attitude)  # a working unit is left exactly as it is

    faulty = motion.with_gyroscope_offset(drive, 0.6)
    attitude, corrected, drift = gyro.check_attitude(faulty, pairs)
    first = np.flatnonzero(corrected)[0]
    assert 8 < drive.distance[first] < 14 and corrected[first:].all()
    np.testing.assert_allclose(drift[-1], [0, 0.3, 0.6], atol=0.06)
    assert error_over_3_m(drive, faulty.attitude)[-50:].min() > 1.8
    assert error_over_3_m(drive, attitude)[-50:].max() < 0.3
    np.testing.assert_allclose(attitude @ attitude.transpose(0, 2, 1), np.tile(np.eye(3), (201, 1, 1)), atol=1e-12)


def test_other_attitudes_keep_the_steps(drawn):
    same = motion.with_attitude(drawn, drawn.attitude)
    np.testing.assert_allclose(same.path, drawn.path, atol=1e-12)
    faulty = motion.with_gyroscope_offset(drawn, 1.0)
    np.testing.assert_allclose(motion.with_attitude(faulty, drawn.attitude).path, drawn.path, atol=1e-3)


# ----------------------------------------------------------------------------------------- contact with the ground


def test_places_where_the_wheels_stand(ready):
    keys = motion.key_images(ready)
    places = contact.contact_places(ready, keys)
    rotation, camera = motion.camera_poses(ready, keys)
    for t in (3, 8):
        driven, x, y, log_depth = places[t].T
        assert len(driven) > 20 and (driven > ready.distance[keys[t]]).all()
        rays = np.stack([(x + 1) * 256 - LENS[0, 2], (y + 1) * 160 - LENS[1, 2]], 1) / LENS[0, 0]
        points = np.exp(log_depth)[:, None] * np.c_[rays, np.ones(len(rays))] @ rotation[t].T + camera[t]
        np.testing.assert_allclose(points[:, 2], -ORIGIN_HEIGHT, atol=2e-3)  # on the ground
        beside = [np.linalg.norm(ready.path[:, :2] - point[:2], axis=1).min() for point in points]
        np.testing.assert_allclose(beside, HALF_TRACK, atol=0.03)  # in the track of a wheel


def test_only_touched_places_are_given(ready):
    keys = motion.key_images(ready)
    places = contact.contact_places(ready, keys)
    assert len(contact.touched_places(ready, keys, 0, places)[0]) == 0
    back, xy, log_depth = contact.touched_places(ready, keys, 20, places)
    assert back.shape == (96,) and xy.shape == (96, 2) and log_depth.shape == (96,)
    assert back.min() >= 1 and back.max() <= 13 and np.abs(xy).max() <= 1
    for age, place in zip(back, np.c_[xy, log_depth]):
        rows = places[20 - age]
        row = rows[np.abs(rows[:, 1:] - place).sum(1).argmin()]
        assert row[0] <= ready.distance[keys[20]]
    np.testing.assert_array_equal(xy, contact.touched_places(ready, keys, 20, places)[1])


def test_standing_plane(ready):
    normal, height = contact.standing_plane(ready, 5)
    in_world = ready.attitude[5] @ ready.camera_in_vehicle[:3, :3] @ normal
    np.testing.assert_allclose(in_world, [0, 0, 1], atol=1e-9)  # the ground is level, the vehicle is not
    camera = ready.path[5] + ready.attitude[5] @ ready.camera_in_vehicle[:3, 3]
    assert height == pytest.approx(camera[2] - ready.path[5, 2] + ORIGIN_HEIGHT * np.cos(np.radians(UP)), abs=1e-9)


def test_signals(ready):
    keys = motion.key_images(ready)
    image = ready.image(keys[5])
    turn, up, left, sharpness = contact.picture_signals(ready, keys, 5, image)
    assert turn == pytest.approx(2.0 / 20, abs=1e-3)
    assert (up, left) == (pytest.approx(UP / 4), pytest.approx(LEFT / 4))
    assert sharpness > contact.picture_signals(ready, keys, 5, cv2.GaussianBlur(image, (0, 0), 3))[3]


# ------------------------------------------------------------------------------------- numbers of the research code

# Path, places, plane and signals for a direction of travel of 1 degree up and 0.5 degrees to the right all the time.
# The direction from the images at a quarter, half and three quarters of the images and at the last one. The check of
# the gyroscope with an offset of 0.5 degrees per metre: first corrected image, number of them, forward axis at the end.
RESEARCH = {
    "tail_a": dict(
        images=511,
        keys=(148, 242, 486),
        path_end=[-32.73874429, -88.992824728, 5.656833973],
        touched=[13641, 119454, 12170.518965613, 747.213616884, 3749.720018907],
        plane=[-0.009728303, -0.998976017, -0.044184574, 0.469636282],
        signals=[0.217026673, 0.25, -0.125, -0.021484477],
        direction=[[0.1211, 2.1948], [0.2118, 3.6476], [0.0904, 2.7986], [-1.8927, 10.2675]],
        corrected=(63, 448),
        forward=[-0.80128565, -0.584389795, 0.12817907],
    ),
    "tail_c": dict(
        images=707,
        keys=(111, 352, 685),
        path_end=[48.400396277, -36.452967702, 1.241895438],
        touched=[10166, 92825, 8768.112874905, 753.688513048, 3005.75427864],
        plane=[-0.01082189, -0.998938025, -0.044785151, 0.469636282],
        signals=[0.081347113, 0.25, -0.125, 0.156659005],
        direction=[[0.3879, -0.8584], [0.5084, -1.7125], [0.251, -1.5146], [-0.0412, -2.2196]],
        corrected=(122, 585),
        forward=[0.826499456, -0.562646877, -0.018087069],
    ),
    "rellis_00004": dict(
        images=899,
        keys=(363, 493, 898),
        path_end=[40.549429414, -197.563020525, 10.333508605],
        touched=[30906, 347574, 51035.438021898, -1183.689449081, 23157.103987925],
        plane=[-0.007220068, -0.999152126, -0.040532697, 0.991848914],
        signals=[0.140248745, 0.25, -0.125, 0.17960323],
        direction=[[-0.0827, 0.0656], [-0.0982, -0.057], [0.0483, 0.8329], [-0.1276, 0.085]],
        corrected=(117, 782),
        forward=[0.597475082, -0.801702025, 0.017244983],
    ),
}


@pytest.mark.parametrize("name", RESEARCH)
def test_numbers_of_the_research_code(name):
    if not (DRIVES / f"{name}.npz").exists():
        pytest.skip(f"{DRIVES / name}.npz is not there")
    known, stored = RESEARCH[name], Drive.load(DRIVES / f"{name}.npz")
    assert len(stored) == known["images"]

    drive = motion.prepare(stored, np.tile([1.0, -0.5], (len(stored), 1)))
    keys = motion.key_images(drive)
    assert (len(keys), keys[len(keys) // 2], keys[-1]) == known["keys"]
    np.testing.assert_allclose(drive.path[-1], known["path_end"], atol=1e-5)
    places = contact.contact_places(drive, keys)
    touched = [np.c_[contact.touched_places(drive, keys, t, places)] for t in range(len(keys))]
    back, x, y, log_depth = np.concatenate(touched).sum(0)
    np.testing.assert_allclose([sum(map(len, touched)), back, log_depth, x, y], known["touched"], atol=1e-5)
    normal, height = contact.standing_plane(drive, 0)
    np.testing.assert_allclose([*normal, height], known["plane"], atol=1e-5)
    signals = [contact.picture_signals(drive, keys, t, drive.image(key)) for t, key in enumerate(keys)]
    np.testing.assert_allclose(np.mean(signals, 0, dtype=float), known["signals"], atol=1e-5)

    level = motion.with_mounting(stored)
    pairs = direction.match_drive(level)
    found = direction.solve_direction(level, pairs)
    n = len(level)
    np.testing.assert_allclose(found[[n // 4, n // 2, 3 * n // 4, n - 1]], known["direction"], atol=0.02)
    attitude, corrected, _ = gyro.check_attitude(motion.with_gyroscope_offset(level, 0.5), pairs)
    assert np.abs(np.array([corrected.argmax(), corrected.sum()]) - known["corrected"]).max() <= 2
    np.testing.assert_allclose(attitude[-1, :, 0], known["forward"], atol=1e-3)
