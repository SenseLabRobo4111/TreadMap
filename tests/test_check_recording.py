"""Tests of the program that checks a recording in the field, docs/field_recording/tools/check_recording.py.

They write short ROS 1 recordings and need rosbags.
"""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROGRAM = Path(__file__).resolve().parents[1] / "docs" / "field_recording" / "tools" / "check_recording.py"
SECONDS = 36


def turn_at(seconds: float) -> float:
    """Yaw rate of the drawn drive, rad/s. The vehicle stands for 10 s."""
    return 0.3 * np.sin(seconds - 10) if seconds > 10 else 0.0


class Bag:
    """Writes a recording with the four sensors."""

    def __init__(self, path: Path) -> None:
        from rosbags.rosbag1 import Writer
        from rosbags.typesys import Stores, get_typestore

        self.store, self.writer = get_typestore(Stores.ROS1_NOETIC), Writer(path)
        self.writer.open()
        self.connections = {}

    def write(self, topic: str, kind: str, seconds: float, **content) -> None:
        """Adds a message. seconds: since the start, by the clock of the sensor and by the one of the computer."""
        if topic not in self.connections:
            self.connections[topic] = self.writer.add_connection(topic, kind, typestore=self.store)
        types, nanoseconds = self.store.types, round((1000 + seconds) * 1e9)
        stamp = types["builtin_interfaces/msg/Time"](*divmod(nanoseconds, 10**9))
        header = types["std_msgs/msg/Header"](seq=0, stamp=stamp, frame_id="")
        message = types[kind](header=header, **content)
        self.writer.write(self.connections[topic], nanoseconds, self.store.serialize_ros1(message, kind))

    def vector(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        return self.store.types["geometry_msgs/msg/Vector3"](x=x, y=y, z=z)


def write_recording(path: Path, late: float = 0.0, joints: bool = False) -> None:
    """A drive of 26 m with turns.

    late: the wheels report a turn so many seconds too late. joints: they report the turn rates of the wheels.
    """
    bag, random = Bag(path), np.random.default_rng(0)
    picture = cv2.GaussianBlur(random.integers(0, 256, (720, 1280, 3), np.uint8), (0, 0), 1.5)
    jpeg = cv2.imencode(".jpg", picture)[1].ravel()
    types, nine = bag.store.types, np.zeros(9)
    for n in range(100 * SECONDS):
        t = n / 100
        gyroscope = bag.vector(*random.normal(0, 0.001, 2), turn_at(t))
        rest = dict(orientation=types["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0))
        rest |= dict(orientation_covariance=nine, angular_velocity_covariance=nine, linear_acceleration_covariance=nine)
        still = bag.vector(z=9.81)
        bag.write("/imu", "sensor_msgs/msg/Imu", t, angular_velocity=gyroscope, linear_acceleration=still, **rest)
        speed = 1.0 if t > 10 else 0.0
        if n % 5 == 0 and joints:
            wheels = dict(name=["left", "right"], position=np.zeros(2), effort=np.zeros(2))
            bag.write("/joints", "sensor_msgs/msg/JointState", t, velocity=np.full(2, speed / 0.2), **wheels)
        elif n % 5 == 0:
            twist = types["geometry_msgs/msg/Twist"](linear=bag.vector(speed), angular=bag.vector(z=turn_at(t - late)))
            bag.write("/speed", "geometry_msgs/msg/TwistStamped", t, twist=twist)
        if n % 10 == 0:
            cloud = dict(height=1, width=20000, fields=[], is_bigendian=False, point_step=0, row_step=0, is_dense=True)
            bag.write("/points", "sensor_msgs/msg/PointCloud2", t, data=np.zeros(0, np.uint8), **cloud)
            bag.write("/camera", "sensor_msgs/msg/CompressedImage", t, format="jpeg", data=jpeg)
    bag.writer.close()


@pytest.fixture
def check(monkeypatch):
    """Runs the program and returns the lines of its report without the first and the last ones."""
    pytest.importorskip("rosbags")
    spec = importlib.util.spec_from_file_location("check_recording", PROGRAM)
    program = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_recording", program)
    spec.loader.exec_module(program)

    def run(path: Path, *options: str) -> list[str]:
        monkeypatch.setattr(sys, "argv", ["check_recording.py", str(path), *options])
        program.main()
        assert cv2.imread(str(path.parent / "preview.jpg")).shape == (540, 1440, 3)
        return (path.parent / "report.txt").read_text().splitlines()[1:-2]

    return run


def test_a_good_recording_passes(check, tmp_path):
    write_recording(tmp_path / "A1.bag")
    lines = check(tmp_path / "A1.bag")
    assert len(lines) == 28 and [line for line in lines if not line.startswith("OK")] == []
    assert any("clocks differ by 0 ms" in line and "axis z" in line for line in lines)
    assert any("Driven 26 m" in line for line in lines)


def test_a_late_clock_is_found(check, tmp_path):
    write_recording(tmp_path / "A2.bag", late=0.13)
    bad = [line for line in check(tmp_path / "A2.bag") if line.startswith("CHECK")]
    assert len(bad) == 1 and "clocks differ by -130 ms" in bad[0]


def test_turn_rates_of_the_wheels_need_their_radius(check, tmp_path):
    write_recording(tmp_path / "A3.bag", joints=True)
    bad = [line for line in check(tmp_path / "A3.bag") if line.startswith("CHECK")]
    assert len(bad) == 1 and "--radius" in bad[0]
    assert any("Driven 26 m" in line for line in check(tmp_path / "A3.bag", "--radius", "0.2"))
    with pytest.raises(SystemExit):
        check(tmp_path / "missing.bag")
