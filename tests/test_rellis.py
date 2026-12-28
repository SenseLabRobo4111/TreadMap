"""Tests of the converter of RELLIS-3D, scripts/prepare/rellis.py.

They need rosbags. A short sequence is drawn: the vehicle stands for a second and then drives a curve on level ground
towards a wall. The camera and the beams of its lidar are lower than the calibration says, by the numbers that were
solved for the data set. The depth of the ground is only right if this is corrected, and the one of the wall only if
every point is used at its own time.
"""

import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_check_recording import Bag
from test_metrics import prepare_script

from treadmap.drive import Drive

yaml = pytest.importorskip("yaml")
pytest.importorskip("rosbags")

START, SECONDS = 1000.0, 4.4  # time of the first message, and length of the recording
SPEED, YAW_RATE, STAND = 2.0, 0.3, 1.0  # m/s, rad/s, s
CAMERA_LOWER, BEAMS_LOWER = 0.060, np.radians(0.288)  # metres and radians, against the calibration
LIDAR_HEIGHT, LIDAR_AHEAD = 1.29, 0.2505  # over the ground and before the middle of the vehicle, metres
WALL = 14.0  # from the start to the wall, metres
IMAGES = [*range(8, 34, 2)]  # the first one is taken while the vehicle stands


def lidar_pose(seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turns (n x 3 x 3) and places (n x 3) of the lidar. The middle of the vehicle moves along its -x axis."""
    heading = YAW_RATE * np.maximum(np.asarray(seconds, float) - STAND, 0)
    turn = Rotation.from_euler("z", heading[:, None]).as_matrix()
    middle = -SPEED / YAW_RATE * np.stack([np.sin(heading), 1 - np.cos(heading), 0 * heading], -1)
    return turn, middle - LIDAR_AHEAD * turn[:, :, 0]


def camera_on_lidar(lower: float = 0.0) -> np.ndarray:
    """Pose of a camera that looks along -x of the lidar and a little down, 4 x 4. lower: metres, in its own axes."""
    pose = np.eye(4)
    along = np.array([[0, 0, -1.0], [1, 0, 0], [0, -1, 0]])
    pose[:3, :3] = along @ Rotation.from_euler("xyz", [-3, 0.6, 0.3], degrees=True).as_matrix()
    pose[:3, 3] = [-0.25, 0.05, -0.24] + lower * pose[:3, 1]
    return pose


def distances(rays: np.ndarray, places: np.ndarray) -> np.ndarray:
    """How far it is along each ray to the ground or to the wall. rays (n x 3) and their starts: axes of the path."""
    down, ahead = np.maximum(-rays[:, 2], 1e-9), np.maximum(-rays[:, 0], 1e-9)
    return np.minimum((places[..., 2] + LIDAR_HEIGHT) / down, (places[..., 0] + WALL) / ahead)


def sweep(start: float) -> tuple[np.ndarray, np.ndarray]:
    """Points of a sweep as the driver of the lidar gives them, and nanoseconds since its start.

    64 beams, 45 degrees to both sides of -x. The driver believes that the beams point higher than they do.
    """
    side, up = (np.radians(x) for x in np.meshgrid(np.arange(-45, 45, 0.35), np.linspace(-16.6, 16.6, 64)))
    seconds = (0.05 + 0.1 * side / (2 * np.pi)).ravel()  # it passes -x in the middle of the sweep
    rays = np.stack([-np.cos(up) * np.cos(side), np.cos(up) * np.sin(side), np.sin(up)], -1).reshape(-1, 3)
    turns, places = lidar_pose(start + seconds)
    far = distances(np.einsum("nij,nj->ni", turns, rays), places)
    points = rays * np.where(far < 40, far, 0)[:, None]  # 0: nothing comes back
    points[:, 2] += BEAMS_LOWER * np.hypot(points[:, 0], points[:, 1])
    return points, np.round(seconds * 1e9)


def write_recording(path: Path) -> None:
    """Recording with the lidar, the wheels and the inertial unit of the vehicle."""
    bag = Bag(path)  # its clock begins at START
    types, nine, many = bag.store.types, np.zeros(9), np.zeros(36)
    names = {"x": (0, 7), "y": (4, 7), "z": (8, 7), "t": (20, 6)}  # place in a point of 48 bytes, and kind of number
    fields = [types["sensor_msgs/msg/PointField"](name, at, kind, 1) for name, (at, kind) in names.items()]
    layout = np.dtype(dict(names=[*names], formats=["<f4"] * 3 + ["<u4"], offsets=[0, 4, 8, 20], itemsize=48))
    level = types["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0)
    still = types["geometry_msgs/msg/Pose"](position=types["geometry_msgs/msg/Point"](0.0, 0.0, 0.0), orientation=level)
    for n in range(int(100 * SECONDS)):
        time = n / 100
        drives = time > STAND
        rates = bag.vector(0.01, -0.02, 0.03 + YAW_RATE * drives)  # with an offset of the gyroscope
        rest = dict(orientation=level, orientation_covariance=nine, angular_velocity_covariance=nine)
        rest |= dict(linear_acceleration=bag.vector(z=9.81), linear_acceleration_covariance=nine)
        bag.write("/imu/data_raw", "sensor_msgs/msg/Imu", time + 0.0269, angular_velocity=rates, **rest)
        if n % 2 == 0:
            speed = bag.vector(1.023 * SPEED * drives), bag.vector(z=YAW_RATE * drives)
            twist = types["geometry_msgs/msg/TwistWithCovariance"](types["geometry_msgs/msg/Twist"](*speed), many)
            place = types["geometry_msgs/msg/PoseWithCovariance"](still, many)
            topic = "/warthog_velocity_controller/odom"
            bag.write(topic, "nav_msgs/msg/Odometry", time, child_frame_id="", pose=place, twist=twist)
        if n % 10 == 0:
            points, late = sweep(time)
            cloud = np.zeros(len(points), layout)
            cloud["x"], cloud["y"], cloud["z"], cloud["t"] = *points.T, late
            shape = dict(height=64, width=len(cloud) // 64, point_step=48, row_step=48 * len(cloud) // 64)
            data = np.frombuffer(cloud.tobytes(), np.uint8)
            shape |= dict(fields=fields, is_bigendian=False, is_dense=True, data=data)
            bag.write("/os1_cloud_node/points", "sensor_msgs/msg/PointCloud2", time, **shape)
    bag.writer.close()


def write_sequence(folder: Path) -> None:
    """Images, poses and calibration as in the data set. Images are taken 30 ms after the start of every sweep."""
    sequence, camera = folder / "Rellis-3D" / "00003", camera_on_lidar()
    (sequence / "pylon_camera_node").mkdir(parents=True)
    starts = np.arange(0, SECONDS, 0.1)
    for name, times in (("", starts), ("_mid", starts + 0.05), ("_image", starts + 0.03)):
        turns, places = lidar_pose(times)
        np.savetxt(sequence / f"times{name}.txt", START + times, fmt="%.6f")
        np.savetxt(sequence / f"poses{name}.txt", np.concatenate([turns, places[..., None]], 2).reshape(-1, 12), "%.8f")
    for n in range(len(starts)):
        picture = np.full((300, 480, 3), n, np.uint8)
        cv2.imwrite(str(sequence / "pylon_camera_node" / f"frame{n:06d}-{1000 + n // 10}_{n % 10}30.jpg"), picture)
    q, t = Rotation.from_matrix(camera[:3, :3]).as_quat(), camera[:3, 3]
    link = dict(q=dict(zip("xyzw", q.tolist())), t=dict(zip("xyz", t.tolist())))
    (sequence / "transforms.yaml").write_text(yaml.safe_dump({"os1_cloud_node-pylon_camera_node": link}))
    unit = np.diag([-1.0, -1, 1, 1])
    calibration = {
        "transforms_T_anchor_sensor": {"warthog_imu": unit.tolist()},
        "transforms_T_anchor_sensor_by_sequence": {"00003": {"pylon_camera": camera.tolist()}},
        "cameras": {"pylon_camera": {"K": [[706.0, 0, 227], [0, 705, 158], [0, 0, 1]], "dist": [-0.12, 0, 0, 0, 0]}},
    }
    (folder / "calibration.yaml").write_text(yaml.safe_dump(calibration))


@pytest.fixture(scope="module")
def rellis():
    """The script. It uses the images of the drawn sequence when it is asked for 00003."""
    prepare_script("shared")
    script = prepare_script("rellis")
    script.ANNOTATED["00003"] = IMAGES
    return script


@pytest.fixture(scope="module")
def drawn(tmp_path_factory) -> Path:
    """Folder with the drawn sequence, and with its recording once packed and once unpacked."""
    folder = tmp_path_factory.mktemp("rellis")
    write_sequence(folder)
    unpacked = folder / "unpacked" / "00003" / "trail.bag"
    unpacked.parent.mkdir(parents=True)
    write_recording(unpacked)
    (folder / "packed").mkdir()
    with zipfile.ZipFile(folder / "packed" / "00003_20210224.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(unpacked, unpacked.name)
    return folder


def convert(rellis, monkeypatch, folder: Path, recordings: Path) -> Path:
    """Runs the script as from the command line and returns the drive file."""
    out = recordings / "drives"
    options = ["--recordings", recordings, "--calibration", folder / "calibration.yaml", "--output", out]
    words = ["rellis.py", folder / "Rellis-3D", "--sequences", "00003", *options]
    monkeypatch.setattr(sys, "argv", [str(word) for word in words])
    rellis.main()
    return out / "rellis_00003.npz"


def true_depth(lens: np.ndarray, seconds: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Depth at places in the image that is taken at a time, metres."""
    turns, places = lidar_pose(np.array([seconds]))
    camera = camera_on_lidar(CAMERA_LOWER)
    rays = np.stack([(x - lens[0, 2]) / lens[0, 0], (y - lens[1, 2]) / lens[1, 1], np.ones(len(x))], 1)
    return distances(rays @ (turns[0] @ camera[:3, :3]).T, places[0] + turns[0] @ camera[:3, 3])


def test_lidar_depth_is_what_the_image_shows(rellis, monkeypatch, drawn):
    drive = Drive.load(convert(rellis, monkeypatch, drawn, drawn / "unpacked"))
    np.testing.assert_allclose(drive.times, START + 0.03 + 0.1 * np.array(IMAGES), atol=1e-6)
    for i, time in enumerate(drive.times - START):
        depth = drive.true_depth(i)
        v, u = np.nonzero(depth)
        assert len(v) > 30000 and u.min() < 5 and u.max() > 506
        corners = [true_depth(drive.lens, time, u + a, v + b) for a in (0, 1) for b in (0, 1)]
        nearest, farthest = np.min(corners, 0), np.max(corners, 0)  # a point lies anywhere in its pixel
        assert (depth[v, u] > 0.999 * nearest).all() and (depth[v, u] < 1.001 * farthest).all()


def test_own_motion_and_true_motion_agree(rellis, monkeypatch, drawn):
    drive = Drive.load(convert(rellis, monkeypatch, drawn, drawn / "unpacked"))
    turns, places = lidar_pose(0.03 + 0.1 * np.array(IMAGES))
    drawn_path = places + turns @ camera_on_lidar()[:3, 3]
    own, true, known = (np.linalg.norm(np.diff(p, axis=0), axis=1) for p in (drive.path, drive.true_path, drawn_path))
    np.testing.assert_allclose(true, known, atol=2e-4)
    np.testing.assert_allclose(own[1:], known[1:], rtol=0.01)  # in the first step, the vehicle starts with a jerk
    np.testing.assert_allclose(drive.path - drive.path[0], drive.true_path - drive.true_path[0], atol=0.03)
    np.testing.assert_allclose(drive.attitude, drive.true_attitude, atol=np.radians(0.2))
    np.testing.assert_allclose(drive.camera_height, 0.992)


def test_packed_and_unpacked_recordings_give_the_same_drive(rellis, monkeypatch, drawn):
    one, two = (np.load(convert(rellis, monkeypatch, drawn, drawn / kind)) for kind in ("packed", "unpacked"))
    assert set(one.files) == set(two.files)
    for name in one.files:
        np.testing.assert_array_equal(one[name], two[name])


def test_a_recording_that_is_cut_off_or_missing_is_refused(rellis, monkeypatch, drawn, tmp_path):
    with pytest.raises(SystemExit, match="one recording of 00003"):
        convert(rellis, monkeypatch, drawn, tmp_path)
    whole, cut = drawn / "unpacked" / "00003" / "trail.bag", tmp_path / "00003" / "cut.bag"
    cut.parent.mkdir()
    cut.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    with pytest.raises(SystemExit, match="does not cover all images"):
        convert(rellis, monkeypatch, drawn, tmp_path)


def test_only_points_towards_the_camera_are_kept(rellis):
    angle = np.radians(np.arange(0, 360, 1.0) + 0.5)
    points = 5 * np.stack([-np.cos(angle), np.sin(angle), 0 * angle], 1).astype(np.float32)
    kept, seconds = rellis.towards_camera(np.concatenate([points, 0.1 * points]), np.r_[angle, angle])
    assert len(kept) == len(seconds) == 60 and (np.abs(np.degrees(np.arctan2(kept[:, 1], -kept[:, 0]))) < 30).all()


def test_numbers_of_the_annotated_images(rellis):
    known = prepare_script("rellis").ANNOTATED  # as they are in the script
    assert [len(images) for images in known.values()] == [1200, 1161, 2074, 900, 899]
    for images in known.values():
        steps = np.diff(images)
        assert images[0] == 0 and set(steps) <= {1, 2} and (steps == 1).sum() <= 2
