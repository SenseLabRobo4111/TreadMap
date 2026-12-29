"""Tests of the errors, the intervals, the height map and the parts that make drives out of recordings.

Most of them use a small drive that is made here: a vehicle on level ground whose wheels sink a little, with a wall
beside the way. The last test judges three real drives and compares the errors with the ones of the paper. It needs two
folders and is skipped without them:
drives/    the prepared drives tail_c, tail_a and scout_1018_00_gray
research/  the results of the research code on them, from which the numbers of the paper were made
"""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from treadmap import heightmap, metrics, motion
from treadmap.drive import HEIGHT, WIDTH, Drive, map_array

LENS = np.array([[400.0, 0, 256], [0, 400.0, 140], [0, 0, 1]])
ORIGIN_HEIGHT, HALF_TRACK, STEP, SINKING = 0.4, 0.3, 0.1, 0.03  # metres
DRIVES, RESEARCH = Path("drives"), Path("research")  # seen from the folder in which pytest is started


def camera_pose() -> np.ndarray:
    """Camera 1 m over the ground, looking forward and 8 degrees down."""
    pose = np.eye(4)
    s, c = np.sin(np.radians(8)), np.cos(np.radians(8))
    pose[:3, :3] = np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]])
    pose[:3, 3] = [0.2, 0, 0.6]
    return pose


def ground_depth(sinking: float = SINKING) -> np.ndarray:
    """Depth of level ground that lies higher than the wheels by the sinking, 0 above the horizon."""
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH]
    rays = np.stack([(u + 0.5 - LENS[0, 2]) / LENS[0, 0], (v + 0.5 - LENS[1, 2]) / LENS[1, 1], np.ones(u.shape)], -1)
    down = -(rays @ camera_pose()[:3, :3].T)[..., 2]
    height = camera_pose()[2, 3] + ORIGIN_HEIGHT - sinking
    return np.where(down > height / 30, height / np.maximum(down, 1e-3), 0).astype(np.float32)


def write_drive(path: Path, n: int = 260, wall: bool = False) -> Path:
    """A straight drive of (n - 1) * STEP metres on level ground."""
    depth = ground_depth()
    if wall:  # stands 3 m ahead in the right half of all images
        depth[:, 256:] = np.where((depth[:, 256:] > 3) | (depth[:, 256:] == 0), 3, depth[:, 256:])
    image = np.full((HEIGHT, WIDTH, 3), (60, 120, 180), np.uint8)
    jpeg = cv2.imencode(".jpg", image[..., ::-1])[1].ravel()
    pixels = np.flatnonzero(depth)
    way = np.stack([STEP * np.arange(n), np.zeros(n), np.zeros(n)], 1)
    level = np.tile(np.eye(3), (n, 1, 1))
    np.savez(
        path,
        J=np.tile(jpeg, n),
        Jo=np.arange(n + 1) * len(jpeg),
        Si=np.tile(pixels.astype(np.uint32), n),
        Sd=np.tile(depth.ravel()[pixels].astype(np.float16), n),
        So=np.arange(n + 1) * len(pixels),
        K=LENS,
        Tc=camera_pose(),
        t=0.1 * np.arange(n),
        Rv=level,
        pv=way,
        Rb=level,
        pg=way,
        top=ORIGIN_HEIGHT,
        track=HALF_TRACK,
        mounting_angle=0.0,
    )
    return path


def ready(path: Path) -> Drive:
    """A drive for the judge. The direction of travel plays no role there."""
    drive = Drive.load(path)
    return motion.prepare(drive, direction=np.zeros((len(drive), 2)))


@pytest.fixture(scope="module")
def drive(tmp_path_factory) -> Drive:
    return ready(write_drive(tmp_path_factory.mktemp("drives") / "level.npz"))


def maps(drive: Drive, factor: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Key images of a drive and depth maps that are too far away by a factor."""
    keys = motion.key_images(drive)
    depth = np.where(ground_depth() > 0, ground_depth(), 60) * factor
    return keys, np.broadcast_to(depth, (len(keys), HEIGHT, WIDTH))


# ---------------------------------------------------------------------------------------------------------- errors


def test_perfect_depth_has_no_error(drive):
    keys, depth = maps(drive)
    true = ground_depth(sinking=0.0)
    seen = ground_depth()
    gap = np.log(true[250, 256] / seen[250, 256])
    errors = metrics.score_drive(drive, keys, depth, np.full(len(keys), gap))
    assert len(errors.image) == len(keys) - metrics.FIRST_KEY_IMAGE
    np.testing.assert_allclose(errors.seen, 0, atol=5e-4)  # the lidar depth is stored with half precision
    np.testing.assert_allclose(errors.shape, 0, atol=5e-4)
    np.testing.assert_allclose(errors.size, 0, atol=5e-4)
    np.testing.assert_allclose(errors.within_10cm, 1)
    np.testing.assert_allclose(errors.map[np.isfinite(errors.map)], 0, atol=1e-3)
    judged = np.isfinite(errors.carries)
    assert judged[:-25].all() and not judged[-1]  # at the end of the drive, no wheel stands ahead any more
    np.testing.assert_allclose(errors.carries[judged], 0, atol=5e-3)  # a place lies anywhere in its pixel


def test_wrong_size_and_sinking(drive):
    keys, depth = maps(drive, factor=1.05)
    errors = metrics.score_drive(drive, keys, depth)
    camera = drive.camera_height
    np.testing.assert_allclose(errors.size, np.log(1.05), atol=1e-3)
    np.testing.assert_allclose(errors.seen, 0.05 * (camera - SINKING), atol=1e-3)  # the same at every distance
    np.testing.assert_allclose(errors.shape, 0, atol=1e-3)
    known = np.isfinite(errors.map)  # some cells at the border are seen by the lidar only
    np.testing.assert_allclose(errors.map[known], 0.05 * (camera - SINKING), atol=2e-3)
    too_deep = 1.05 * (camera - SINKING) - camera  # one ground only, judged where the wheels stand
    np.testing.assert_allclose(np.nanmean(errors.carries), abs(too_deep), atol=5e-3)


def test_an_error_has_no_sign_above_the_horizon(tmp_path):
    """A low camera looks at a wall, whose upper part it sees above the horizon."""
    drive = replace(ready(write_drive(tmp_path / "wall.npz", wall=True)), origin_height=-0.1)
    keys, judge = motion.key_images(drive), metrics.Judge(drive)
    pixels, true = judge.ground_pixels(keys[20])
    assert (judge.down[pixels] < 0).mean() > 0.05
    true_height, height = (judge.points(keys[20], pixels, depth)[:, 2] for depth in (true, 1.05 * true))
    errors = metrics.score_drive(drive, keys, np.broadcast_to(1.05 * drive.true_depth(0), (len(keys), HEIGHT, WIDTH)))
    seen = errors.seen[errors.image == keys[20]]
    np.testing.assert_allclose(seen, np.abs(height - true_height).mean(), rtol=1e-5)


def test_images_without_a_number_are_left_out(drive):
    keys, depth = maps(drive)
    depth = depth.copy()
    depth[20] = np.nan
    errors = metrics.score_drive(drive, keys, depth)
    assert keys[20] not in errors.image and keys[21] in errors.image


def test_what_cannot_be_judged_is_refused(drive):
    with pytest.raises(ValueError, match="no truth"):
        metrics.Judge(replace(drive, true_pixel=None))
    keys, depth = maps(drive)
    with pytest.raises(ValueError, match="shape"):
        metrics.score_drive(drive, keys, depth.transpose(0, 2, 1))


def test_places_behind_a_wall_are_left_out(tmp_path):
    drive = ready(write_drive(tmp_path / "wall.npz", wall=True))
    judge = metrics.Judge(drive)
    pixels, depth = judge.later_places(100)
    right = pixels % WIDTH >= 256
    assert depth[right].max() < 3 / 0.8  # what the right wheel reaches farther ahead lies behind the wall
    assert depth[~right].max() > 10
    np.testing.assert_allclose(depth, ground_depth(sinking=0).ravel()[pixels], rtol=0.02)


# ------------------------------------------------------------------------------------------------------- intervals


def test_means_are_taken_over_images_then_drives():
    drives = [(np.array([1.0, 3.0]), np.array([1.0, 12.0])), (np.full(100, 6.0), np.linspace(0, 99, 100))]
    mean = metrics.mean_over_drives(drives)
    assert mean.value == pytest.approx(4.0) and mean.drives == [2.0, 6.0]
    assert mean.low == pytest.approx(3.5) and mean.high == pytest.approx(4.5)
    assert metrics.mean_over_drives([(np.zeros(0), np.zeros(0))]) is None
    assert metrics.mean_over_drives([*drives, (np.zeros(0), np.zeros(0))]).drives == [2.0, 6.0, None]


def test_interval_is_drawn_from_pieces():
    random = np.random.default_rng(0)
    distance = np.arange(0, 1000, 0.5)
    by_piece = random.normal(5, 1, 100)[(distance / metrics.PIECE).astype(int)]  # all images of a piece are alike
    draws = metrics.drawn_means(by_piece, distance, seed=1)
    assert len(draws) == metrics.DRAWS and draws.mean() == pytest.approx(by_piece.mean(), abs=0.02)
    assert draws.std() == pytest.approx(0.1, rel=0.2)  # 1 / sqrt(100 pieces), not 1 / sqrt(2000 images)
    np.testing.assert_array_equal(draws, metrics.drawn_means(by_piece, distance, seed=1))
    uneven = np.array([1.0, 2, 3, 4, 12, 13, 25])  # pieces with four, two and one image
    np.testing.assert_allclose(metrics.drawn_means(np.full(7, 5.0), uneven, seed=1), 5)


def test_measures_of_a_part_of_the_way(drive):
    errors = metrics.score_drive(drive, *maps(drive, factor=0.9))
    counted = errors.distance < 15
    size, distance = metrics.measured(errors, "size", counted)
    np.testing.assert_allclose(size, -100 * np.log(0.9), atol=0.1)  # without its sign, in percent
    assert distance.max() < 15
    _, cells = metrics.measured(errors, "map", counted)
    assert cells.max() < 10  # the second piece of 10 m does not count, a part of its images is missing


# ------------------------------------------------------------------------------------------------------ height map


def test_height_map_of_level_ground(drive, tmp_path):
    keys, depth = maps(drive)
    frame = heightmap.strip_along_way(drive, start=8, length=4, cell=0.1)
    height_map = heightmap.join_depth_maps(drive, keys, depth, frame, start=8, end=12)
    known = np.isfinite(height_map.height)
    middle = frame.shape[1] // 2
    assert frame.shape[0] in (39, 40) and known[:, middle - 10 : middle + 10].mean() > 0.95
    np.testing.assert_allclose(height_map.height[known], SINKING - ORIGIN_HEIGHT, atol=1e-3)
    red, green, blue = height_map.colour[known].T
    assert (red < green).all() and (green < blue).all()

    points = height_map.points()
    np.testing.assert_allclose(points[0, middle, :2] - drive.true_path[80, :2], [0.05, 0.05], atol=1e-6)
    height_map.save_ply(tmp_path / "map.ply")
    header, body = (tmp_path / "map.ply").read_bytes().split(b"end_header\n", 1)
    vertices, faces = (int(line.split()[-1]) for line in header.decode().splitlines() if line.startswith("element"))
    assert vertices == known.sum() and len(body) == 15 * vertices + 13 * faces
    first = np.frombuffer(body[:12], "<f4")
    np.testing.assert_allclose(first, points[known][0], atol=1e-6)
    corners = np.frombuffer(body[15 * vertices :], np.dtype([("count", "u1"), ("corners", "<i4", 3)]))
    assert (corners["count"] == 3).all() and corners["corners"].max() < vertices
    a, b, c = points[known][corners["corners"][0]]
    assert np.cross(b - a, c - a)[2] > 0  # the triangles look up


def test_height_map_without_truth(drive):
    keys, depth = maps(drive)
    frame = heightmap.strip_along_way(drive, start=8, length=2)
    own = replace(drive, true_path=None, true_camera=None)
    assert heightmap.strip_along_way(own, start=8, length=2).shape == frame.shape
    height_map = heightmap.join_depth_maps(own, keys, depth, frame, start=8, end=10)
    assert np.nanmean(height_map.height) == pytest.approx(SINKING - ORIGIN_HEIGHT, abs=1e-3)


# --------------------------------------------------------------------------------------------- drives from recordings


def prepare_script(name: str):
    """A file of the folder scripts/prepare as a module."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "prepare" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def shared():
    """What all scripts in scripts/prepare share."""
    return prepare_script("shared")


@pytest.fixture(scope="module")
def converter(shared):
    """The script for own recordings."""
    pytest.importorskip("yaml")
    return prepare_script("rosbag")


def test_ros_1_recordings_are_read_whole_in_pieces_and_cut_off(shared, tmp_path):
    writer = pytest.importorskip("rosbags.rosbag1").Writer
    typesys = pytest.importorskip("rosbags.typesys")
    store = typesys.get_typestore(typesys.Stores.ROS1_NOETIC)
    header, time = store.types["std_msgs/msg/Header"], store.types["builtin_interfaces/msg/Time"]
    point, message = (store.types[f"geometry_msgs/msg/{name}"] for name in ("Point", "PointStamped"))
    path, start = tmp_path / "small.bag", 1000
    bag = writer(path)
    bag.set_compression(writer.CompressionFormat.LZ4)
    bag.chunk_threshold = 5000  # bytes, so that there are many chunks
    with bag:
        topics = [bag.add_connection(name, message.__msgtype__, typestore=store) for name in ("/often", "/seldom")]
        for n in range(1000):  # 100 per second, and every tenth one on the other topic as well
            stamp = time(sec=start + n // 100, nanosec=n % 100 * 10**7)
            content = message(header(seq=n, stamp=stamp, frame_id=""), point(x=float(n), y=0.0, z=0.0))
            for topic in topics[: 2 if n % 10 == 0 else 1]:
                bag.write(topic, stamp.sec * 10**9 + stamp.nanosec, store.serialize_ros1(content, message.__msgtype__))

    def numbers(file: Path, *wanted) -> list[float]:
        return [found.point.x for _, found in shared.Bag(file).messages(*wanted)]

    assert len(numbers(path)) == 1100
    assert numbers(path, ("/seldom",)) == list(range(0, 1000, 10))
    assert numbers(path, ("/often",), start + 2.0, start + 3.0) == list(range(200, 300))
    cut = tmp_path / "cut.bag"
    cut.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    rest = numbers(cut, ("/often",))
    assert rest == list(range(len(rest))) and 300 < len(rest) < 700


def test_offset_of_the_gyroscope_is_taken_out(shared):
    times = np.arange(0, 20, 0.01)
    drives = times > 5
    turn = np.where(drives, 0.3 * np.sin(times - 5), 0)  # yaw rate, rad/s
    offset, random = np.array([0.01, -0.02, 0.015]), np.random.default_rng(0)
    rates = np.stack([0 * times, 0 * times, turn], 1) + offset + random.normal(0, 0.002, (len(times), 3))
    inertial = np.c_[times, rates, np.tile([0, 0, 9.81], (len(times), 1))]
    wheels = np.stack([times, np.where(drives, 1.0, 0), turn], 1)
    course, stood = shared.own_course(inertial, wheels, 0.0, 19.9, stand=4.5)
    heading = np.arctan2(course.attitudes(times)[:, 1, 0], course.attitudes(times)[:, 0, 0])
    true = np.where(drives, 0.3 * (1 - np.cos(times - 5)), 0)
    assert stood
    np.testing.assert_allclose(heading, true, atol=np.radians(0.3))
    assert course.path(np.array([19.0]))[0, 0] == pytest.approx(np.sum(np.cos(true[500:1900])) * 0.01, abs=0.02)


def test_a_turn_on_the_spot_ends_the_stand(converter):
    times, random = np.arange(0, 10, 0.01), np.random.default_rng(0)
    turn_rate = random.normal([0.02, -0.01, 0.03], 0.01, (len(times), 3))  # an offset and noise
    inertial = np.c_[times, turn_rate, np.tile([0, 0, 9.81], (len(times), 1))]
    wheels = np.stack([times, np.where(times > 6, 1.0, 0), np.full(len(times), np.nan)], 1)
    assert converter.Recording([], inertial, wheels, []).departure == pytest.approx(6, abs=0.1)
    inertial[(times > 4) & (times < 5), 3] += 0.05  # about 3 degrees per second
    assert converter.Recording([], inertial, wheels, []).departure == pytest.approx(4.1, abs=0.1)


def test_points_seen_through_gaps_are_taken_out(shared):
    near = np.array([[x, 0.0, 3.0] for x in np.arange(-0.3, 0.3, 0.02)])
    behind = near * [1, 1, 0] + [0.005, 0.01, 6.0]
    beside = np.array([[3.0, 0.5, 6.0]])
    depth = shared.lidar_image(np.concatenate([near, behind, beside]), LENS, nearest=1.0, window=7)
    assert set(depth[depth > 3.5]) == {6.0} and (depth > 3.5).sum() < 20  # what lies far enough beside the thing stays
    everything = shared.lidar_image(np.concatenate([near, behind, beside]), LENS, nearest=1.0)
    assert (everything > 3.5).sum() > (depth > 3.5).sum()


def test_correction_of_the_lidar_lifts_the_ground(shared):
    mounting = shared.Mounting(lift=0.05, tilt=0.0, up=0.0, left=0.0)
    depth = np.where(ground_depth() < 10, ground_depth(), 0)
    lifted = mounting.corrected_depth(depth, LENS)
    both = (lifted > 0) & (depth > 0) & (depth > 2) & (depth < 8)
    v = np.nonzero(both)[0]
    down = np.sin(np.radians(8)) + (v + 0.5 - LENS[1, 2]) / LENS[1, 1] * np.cos(np.radians(8))
    risen = (depth - lifted)[both] * down
    assert np.median(risen) == pytest.approx(0.05 * np.cos(np.radians(8)), abs=3e-3)
    np.testing.assert_allclose(mounting.corrected_camera(camera_pose()), camera_pose(), atol=1e-12)


def test_a_drive_file_gets_its_name_when_it_is_complete(shared, tmp_path, monkeypatch):
    drive = shared.DriveFile(tmp_path / "B1.npz", LENS, camera_pose())
    for _ in range(3):
        drive.add(shared.jpeg(np.zeros((HEIGHT, WIDTH), np.uint8)))
    own = np.tile(np.eye(3), (3, 1, 1)), np.eye(3)
    fields = dict(top=ORIGIN_HEIGHT, track=HALF_TRACK, mounting_angle=0.0)

    def stopped(file, **arrays) -> None:
        file.write(b"half of a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as broken:
        broken.setattr(np, "savez", stopped)
        with pytest.raises(KeyboardInterrupt):
            drive.save(np.arange(3.0), own, **fields)
    assert not list(tmp_path.glob("*.npz"))  # nothing that another script would take for a drive
    drive.save(np.arange(3.0), own, **fields)
    assert [file.name for file in tmp_path.iterdir()] == ["B1.npz"] and len(Drive.load(tmp_path / "B1.npz")) == 3


def test_small_images_show_what_the_full_ones_show(shared):
    lens, distortion = np.array([[900.0, 0, 650], [0, 900.0, 350], [0, 0, 1]]), np.array([-0.2, 0.05, 0, 0, 0])
    small = shared.SmallImages(lens, distortion, (1280, 720))
    point = np.array([[-0.35, 0.18, 1.0]])
    at = cv2.projectPoints(point[:, None], np.zeros(3), np.zeros(3), lens, distortion)[0].ravel()  # first pixel at 0
    image = np.zeros((720, 1280), np.uint8)
    cv2.circle(image, tuple(int(round(16 * x)) for x in at), 16 * 6, 255, -1, cv2.LINE_AA, shift=4)
    found = cv2.imdecode(small(image), cv2.IMREAD_GRAYSCALE).astype(float)
    v, u = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    middle = np.array([(found * u).sum(), (found * v).sum()]) / found.sum()
    np.testing.assert_allclose(middle, (small.lens @ point[0])[:2], atol=0.1)


@pytest.mark.parametrize("beams", [32, 16])
def test_scans_are_matched_on_flat_ground(shared, converter, beams):
    """Ten poles on a field. The wheels count 8 % too far."""
    random = np.random.default_rng(0)
    poles = random.uniform((-5, -12), (15, 12), (10, 2))
    poles = poles[np.abs(poles[:, 1]) > 2]
    around, up = np.meshgrid(np.radians(np.arange(0, 360, 0.7)), np.radians(np.linspace(-30, 6, beams)))
    rays = np.stack([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)], -1).reshape(-1, 3)
    matcher, poses = converter.PlaneMatcher(), []
    for step in range(40):
        place = np.array([0.1 * step, 0, 0.8])
        far = np.where(rays[:, 2] < 0, place[2] / np.maximum(-rays[:, 2], 1e-3), 99)
        for pole in poles:  # a pole is a disc of 20 cm that faces the lidar
            offset = pole - place[:2]
            ahead = (rays[:, :2] @ offset) / np.linalg.norm(rays[:, :2], axis=1)
            side = np.sqrt(np.maximum(offset @ offset - ahead**2, 0))
            hit = (ahead > 0) & (side < 0.2)
            distance = (ahead - np.sqrt(np.maximum(0.04 - side**2, 0))) / np.linalg.norm(rays[:, :2], axis=1)
            far = np.where(hit & (distance < far), distance, far)
        points = rays * (far + random.normal(0, 0.01, len(far)))[:, None]
        guess = shared.pose(np.eye(3), np.array([0.108 * step, 0, 0]))
        poses.append(matcher.add(points[far < 40], guess))
    poses = np.array(poses)
    np.testing.assert_allclose(poses[-1, :3, 3] - poses[0, :3, 3], [3.9, 0, 0], atol=0.03)  # and not 4.2 m
    assert np.degrees(np.abs(poses[:, 1, 0])).max() < 0.2  # heading


@pytest.mark.parametrize("share, warned", [(1.0, False), (0.9, False), (1.1, True), (0.1, True)])
def test_a_wrong_true_way_is_noticed(shared, converter, capsys, share, warned):
    """share: way that the lidar sees over the way of the wheels."""
    times = np.arange(0, 10, 0.1)
    wheels, lidar = (shared.pose(np.eye(3), times[:, None] * [speed, 0, 0]) for speed in (1.0, share))
    converter.check_way(times, wheels, lidar)
    assert ("CHECK" in capsys.readouterr().out) == warned


# ------------------------------------------------------------------------------------------------- numbers of the paper

# Means over all key images of a drive: seen, carries and shape in cm, size and share within 10 cm in %, map in cm.
PAPER = {
    "tail_c": (2.8661, 4.0495, 1.0830, 6.3304, 99.7998, 3.2003),
    "tail_a": (3.5115, 4.2539, 1.6552, 5.8113, 96.6318, 2.9477),
    "scout_1018_00_gray": (3.4953, 2.6643, 3.0069, 1.5495, 95.9808, 3.9343),
}
MEASURES = ("seen", "carries", "shape", "size", "within_10cm", "map")


@pytest.mark.parametrize("name", PAPER)
def test_numbers_of_the_paper(name):
    drive_file, result_file = DRIVES / f"{name}.npz", RESEARCH / f"{name}.npz"
    if not drive_file.exists() or not result_file.exists():
        pytest.skip(f"needs {drive_file} and {result_file}")
    result = np.load(result_file)
    errors = metrics.score_drive(ready(drive_file), result["keys"], map_array(result_file, "D"), result["lc"])
    everything = np.ones(len(errors.image), bool)
    for measure, expected in zip(MEASURES, PAPER[name]):
        assert metrics.measured(errors, measure, everything)[0].mean() == pytest.approx(expected, abs=0.001), measure
