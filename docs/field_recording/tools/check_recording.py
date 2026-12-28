#!/usr/bin/env python3
"""Checks one recording on the spot.

    python tools/check_recording.py <recording> [--camera TOPIC] [--imu TOPIC] [--wheels TOPIC] [--lidar TOPIC]

<recording> is a ROS 1 .bag file, a ROS 2 folder, or a single .db3 or .mcap file. The topics are found by their
message types. If there are several of one kind, name the right one with the options. If the wheels report their turn
rates (JointState), give the radius of the wheels in metres with --radius.
Writes report.txt and preview.jpg next to the recording. Every line of the report says OK or CHECK.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


@dataclass(frozen=True)
class Sensor:
    """A kind of sensor that a recording needs."""

    name: str
    types: tuple[str, ...]  # types of its messages, the first one is taken if there are several
    rate: float  # messages per second that are enough


SENSORS = {
    "camera": Sensor("Front camera", ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"), 10),
    "imu": Sensor("Inertial unit", ("sensor_msgs/msg/Imu",), 100),
    "wheels": Sensor(
        "Wheel speeds",
        (
            "nav_msgs/msg/Odometry",
            "geometry_msgs/msg/TwistStamped",
            "geometry_msgs/msg/Twist",
            "sensor_msgs/msg/JointState",
        ),
        20,
    ),
    "lidar": Sensor(
        "Lidar",
        (
            "sensor_msgs/msg/PointCloud2",
            "livox_ros_driver/msg/CustomMsg",
            "livox_ros_driver2/msg/CustomMsg",
            "velodyne_msgs/msg/VelodyneScan",
        ),
        10,
    ),
}
DEPTH_CAMERA = {  # words in the topics of a depth camera. Its images and points are no front camera and no lidar
    "camera": ("depth", "infra", "disparity", "confidence", "range", "nearir", "signal", "reflec"),
    "lidar": ("depth", "camera", "realsense", "kinect"),
}
IMAGES = 60  # so many images are looked at, spread over the recording
PREVIEW = 6  # and so many of them are shown in preview.jpg


class Report:
    """Collects the lines of the report and prints them."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def say(self, ok: bool, text: str) -> None:
        """Adds the result of one check."""
        self.lines.append(f"{'OK   ' if ok else 'CHECK'}  {text}")
        print(self.lines[-1])

    def finish(self, name: str, file: Path) -> None:
        """Counts the points to check and writes the file."""
        bad = sum(line.startswith("CHECK") for line in self.lines)
        end = f"{bad} points to check. Please look at them before the next drive." if bad else "Everything is fine."
        print("\n" + end)
        file.write_text("\n".join([name, *self.lines, "", end]) + "\n")


@dataclass
class Recording:
    """What is kept of the messages of a recording. All times are in seconds."""

    times: dict[str, np.ndarray]  # of every kind of sensor that is there, by the clock of the sensor
    arrivals: dict[str, np.ndarray]  # the same by the clock of the computer
    turn_rate: np.ndarray  # n x 3, from the inertial unit, rad/s
    wheels: np.ndarray  # n x 2, speed (m/s) and turn rate (rad/s), nan where they are not known
    points: list[int] = field(default_factory=list)  # in every scan of the lidar
    images: list[np.ndarray] = field(default_factory=list)  # some of the images, grey


# --------------------------------------------------------------------------------------------------------- reading


def stamp(message, arrival: float) -> float:
    """Time of the sensor in seconds, or the time of arrival if the message has none."""
    header = getattr(message, "header", None)
    if header is None:
        return arrival
    time = header.stamp.sec + header.stamp.nanosec * 1e-9
    return time if time > 0 else arrival


def grey_image(message) -> np.ndarray | None:
    """Grey image out of an image message. None if it cannot be decoded."""
    data = np.frombuffer(bytes(message.data), np.uint8)
    if hasattr(message, "format"):
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    width, encoding = message.width, message.encoding.lower()
    if encoding in ("mono16", "16uc1"):
        return (data.view(np.uint16).reshape(message.height, -1)[:, :width] >> 8).astype(np.uint8)
    rows = data.reshape(message.height, message.step)
    if encoding in ("mono8", "8uc1") or encoding.startswith("bayer"):
        return rows[:, :width]
    if encoding.startswith("yuv422") or encoding in ("yuyv", "uyvy"):
        first = 1 if encoding in ("yuv422", "uyvy") else 0
        return rows[:, first::2][:, :width]
    channels = message.step // width if width else 1
    image = rows[:, : width * channels].reshape(message.height, width, channels)[..., :3]
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY if encoding.startswith("rgb") else cv2.COLOR_BGR2GRAY)


def wheel_values(message, radius: float) -> tuple[float, float]:
    """Speed and turn rate of the vehicle out of a message about the wheels. radius: of the wheels, metres."""
    if hasattr(message, "velocity"):  # turn rate of every wheel, rad/s
        rates = np.asarray(message.velocity, float)
        return (float(rates.mean()) * radius if len(rates) else np.nan), np.nan
    twist = getattr(message, "twist", message)
    twist = getattr(twist, "twist", twist)
    return twist.linear.x, twist.angular.z


def choose_topics(bag: AnyReader, wanted: dict[str, str | None], report: Report) -> dict[str, object]:
    """One connection for every kind of sensor. wanted: topics from the command line, the others are guessed."""
    chosen = {}
    for kind, sensor in SENSORS.items():
        found = [c for c in bag.connections if c.msgtype in sensor.types and c.topic == (wanted[kind] or c.topic)]
        if not found:
            report.say(False, f"{sensor.name}: no topic found")
            continue
        words = DEPTH_CAMERA.get(kind, ())
        found.sort(
            key=lambda c: (any(w in c.topic.lower() for w in words), sensor.types.index(c.msgtype), -c.msgcount)
        )
        chosen[kind], others = found[0], ", ".join(c.topic for c in found[1:])
        print(f"       {sensor.name} = {found[0].topic}" + (f"  (also there: {others})" if others else ""))
    return chosen


def read_messages(bag: AnyReader, chosen: dict[str, object], radius: float) -> Recording:
    """Goes through all messages of the chosen topics once."""
    kinds = {connection.id: kind for kind, connection in chosen.items()}
    times, arrivals = ({kind: [] for kind in chosen} for _ in range(2))
    turn_rate, wheels, points, images = [], [], [], []
    every = max(1, chosen["camera"].msgcount // IMAGES) if "camera" in chosen else 1
    for connection, nanoseconds, raw in bag.messages(connections=list(chosen.values())):
        kind, arrival = kinds[connection.id], nanoseconds * 1e-9
        arrivals[kind].append(arrival)
        if kind == "lidar" and connection.msgtype not in bag.typestore.types:  # the kind of message is not known here
            times[kind].append(arrival)
            continue
        message = bag.deserialize(raw, connection.msgtype)
        times[kind].append(stamp(message, arrival))
        if kind == "imu":
            turn = message.angular_velocity
            turn_rate.append((turn.x, turn.y, turn.z))
        elif kind == "wheels":
            wheels.append(wheel_values(message, radius))
        elif kind == "lidar" and hasattr(message, "width"):
            points.append(message.width * message.height)
        elif kind == "camera" and (len(times[kind]) - 1) % every == 0:
            images.append(grey_image(message))
    times, arrivals = ({kind: np.array(rows) for kind, rows in part.items()} for part in (times, arrivals))
    turn_rate, wheels = np.array(turn_rate).reshape(-1, 3), np.array(wheels, float).reshape(-1, 2)
    return Recording(times, arrivals, turn_rate, wheels, points, [image for image in images if image is not None])


# ---------------------------------------------------------------------------------------------------------- checks


def check_clocks(recording: Recording, report: Report) -> None:
    """Rate, gaps and time stamps of every sensor."""
    for kind, times in recording.times.items():
        name, rate = SENSORS[kind].name, SENSORS[kind].rate
        if len(times) < 3:
            report.say(False, f"{name}: only {len(times)} messages")
            continue
        step = np.diff(times)
        usual, longest, rises = float(np.median(step)), float(step.max()), bool((step > 0).all())
        found = 1 / max(usual, 1e-9)
        report.say(found >= 0.95 * rate, f"{name}: {found:.0f} per second (at least {rate})")
        report.say(longest < max(0.3, 3 * usual), f"{name}: longest gap {longest:.2f} s")
        report.say(rises, f"{name}: time stamps {'always rise' if rises else 'jump back'}")
        delay = float(np.median(recording.arrivals[kind] - times))
        report.say(abs(delay) < 0.2, f"{name}: sensor clock and computer clock differ by {delay * 1000:.0f} ms")


def check_turns(recording: Recording, report: Report) -> None:
    """The vehicle stands still at the start and turns later."""
    turn_rate = np.degrees(recording.turn_rate)
    if len(turn_rate) <= 200:
        return
    times = recording.times["imu"]
    still = turn_rate[: int(np.searchsorted(times, times[0] + 8))].std(0).max()
    report.say(still < 0.5, f"Standing still at the start: gyroscope moves by {still:.2f} deg/s in the first 8 s")
    largest = np.abs(turn_rate).max()
    report.say(largest > 5, f"Largest turn rate {largest:.0f} deg/s (units must be rad/s)")


def check_way(recording: Recording, report: Report) -> None:
    """Length, speed and direction of the drive by the wheels."""
    if len(recording.wheels) <= 50:
        return
    speed = recording.wheels[:, 0]
    if not np.isfinite(speed).any():
        report.say(False, "Wheel speeds: these are turn rates of the wheels, give their radius with --radius")
        return
    way = float(np.sum(np.abs(speed[1:]) * np.diff(recording.times["wheels"])))
    highest, backwards = float(np.nanpercentile(np.abs(speed), 99)), (speed < -0.05).mean()
    report.say(way > 20, f"Driven {way:.0f} m by the wheels")
    report.say(highest < 2.0, f"Speed up to {highest:.1f} m/s (planned 0.5 to 1.5)")
    report.say((speed > -0.05).mean() > 0.98, f"Driving backwards in {100 * backwards:.0f}% of the time")


def best_shift(
    times: np.ndarray, values: np.ndarray, other_times: np.ndarray, others: np.ndarray, step: float = 0.01
) -> tuple[float, float]:
    """Shift of the second curve against the first one at which both agree best (s), and their correlation there."""
    reach = 0.5  # seconds
    grid = np.arange(max(times[0], other_times[0]) + reach, min(times[-1], other_times[-1]) - reach, step)
    if len(grid) < 500:
        return np.nan, np.nan
    first, best = np.interp(grid, times, values), (0.0, -1.0)
    for shift in np.arange(-reach, reach + step / 2, step):
        second = np.interp(grid + shift, other_times, others)
        if first.std() > 1e-4 and second.std() > 1e-4:
            correlation = float(np.corrcoef(first, second)[0, 1])
            best = (float(shift), correlation) if correlation > best[1] else best
    return best


def check_common_clock(recording: Recording, report: Report) -> None:
    """Wheels and gyroscope have to feel the same turns at the same time."""
    by_wheels, turn_rate = recording.wheels[:, 1], recording.turn_rate
    if len(by_wheels) <= 50 or len(turn_rate) <= 200 or not np.isfinite(by_wheels).all():
        return
    tries = []
    for axis in range(3):  # the unit may be mounted in any direction
        for sign in (1, -1):
            curves = recording.times["wheels"], by_wheels, recording.times["imu"], sign * turn_rate[:, axis]
            tries.append((*best_shift(*curves), ("-" if sign < 0 else "") + "xyz"[axis]))
    shift, correlation, axis = max(tries, key=lambda x: -1 if np.isnan(x[1]) else x[1])
    if correlation > 0.6:
        text = f"clocks differ by {shift * 1000:.0f} ms (correlation {correlation:.2f}, gyroscope axis {axis})"
        report.say(abs(shift) < 0.05, f"Wheels and gyroscope: {text}")
    else:
        report.say(False, "Wheels and gyroscope: no common turns found, drive some curves")


def check_lidar(recording: Recording, report: Report) -> None:
    """Number of points in a scan."""
    if recording.points:
        usual = np.median(recording.points)
        report.say(usual > 10000, f"Lidar: {usual:.0f} points per scan")


def check_images(images: list[np.ndarray], report: Report) -> None:
    """Size, brightness and sharpness of the images."""
    height, width = images[0].shape[:2]
    small = [cv2.resize(x, (640, int(640 * height / width)), interpolation=cv2.INTER_AREA) for x in images]
    brightness = np.median([image.mean() for image in images])
    burnt = np.median([(image > 250).mean() for image in images])
    blurred = np.mean([cv2.Laplacian(image, cv2.CV_64F).var() < 40 for image in small])
    report.say(width >= 1280, f"Image size {width} x {height} (at least 1280 x 720)")
    report.say(brightness > 35, f"Brightness {brightness:.0f} of 255")
    report.say(burnt < 0.15, f"Burnt out: {100 * burnt:.0f}% of the image")
    report.say(blurred < 0.2, f"Blurred: {100 * blurred:.0f}% of the images")


def write_preview(images: list[np.ndarray], file: Path) -> None:
    """Writes six images of the recording side by side, three in a row."""
    height, width = images[0].shape[:2]
    chosen = np.linspace(0, len(images) - 1, min(PREVIEW, len(images))).astype(int)
    size = (480, int(480 * height / width))
    tiles = [cv2.resize(images[i], size, interpolation=cv2.INTER_AREA) for i in chosen]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 3)
    cv2.imwrite(str(file), np.vstack([np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]))


# ------------------------------------------------------------------------------------------------------------ main


def main() -> None:
    """Reads the recording, makes all checks and writes the report."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    for kind in SENSORS:
        parser.add_argument(f"--{kind}", metavar="TOPIC")
    parser.add_argument("--radius", type=float, default=np.nan, metavar="METRES")
    args = parser.parse_args()
    path = args.recording
    if not path.exists():
        sys.exit(f"{path} does not exist")
    if path.suffix in (".db3", ".mcap") and (path.parent / "metadata.yaml").exists():
        path = path.parent
    folder, report = path if path.is_dir() else path.parent, Report()

    with AnyReader([path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as bag:
        seconds, messages = bag.duration * 1e-9, sum(c.msgcount for c in bag.connections)
        report.say(seconds > 30, f"Length {seconds:.0f} s, {messages} messages")
        chosen = choose_topics(bag, {kind: getattr(args, kind) for kind in SENSORS}, report)
        recording = read_messages(bag, chosen, args.radius)

    for check in (check_clocks, check_turns, check_way, check_common_clock, check_lidar):
        check(recording, report)
    written = [folder / "report.txt"]
    if recording.images:
        check_images(recording.images, report)
        written.append(folder / "preview.jpg")
        write_preview(recording.images, written[1])
    report.finish(args.recording.name, written[0])
    print("Written: " + " and ".join(map(str, written)))


if __name__ == "__main__":
    main()
