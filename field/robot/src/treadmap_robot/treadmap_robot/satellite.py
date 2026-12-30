"""Satellite positions (GPS, RTK) are kept apart from everything else.

Every drive gets a second small recording `gnss` with all topics of the receiver. The main recording holds none of them.
After the drive, track_local.csv says how the robot has moved in metres from the first point of this drive. It holds no
latitude and no longitude, so that the raw positions can stay with the owners of the robot.

No network, no planner and no guard reads these topics. Only the check and this file do.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np

NAMES = re.compile(r"(gps|gnss|rtk|navsat|fix)", re.IGNORECASE)
TYPES = re.compile(r"(navsat|rtk|rtcm|gnss|gps|nmea|ublox)", re.IGNORECASE)
FIX = "sensor_msgs/msg/NavSatFix"
A, F = 6378137.0, 1 / 298.257223563  # ellipsoid WGS 84
COLUMNS = ["time_s", "east_m", "north_m", "up_m", "status", "accuracy_east_m", "accuracy_north_m", "accuracy_up_m"]
MIDDLE = ["middle_east_m", "middle_north_m", "middle_up_m"]  # only if the place of the antenna is known


def satellite_topics(topics: list[tuple[str, list[str]]]) -> dict[str, str]:
    """All topics of a receiver, by their name or by the kind of their messages: name and kind."""
    return {name: kinds[0] for name, kinds in topics if NAMES.search(name) or any(TYPES.search(k) for k in kinds)}


def outside_pattern(pattern: str, names) -> str:
    """Regular expression for the topics that the main recording leaves out: the one of sites.yaml and these names."""
    parts = [pattern] if pattern else []
    return "|".join(parts + [f"^{re.escape(n)}$" for n in sorted(names)])


def to_earth(latitude, longitude, height) -> np.ndarray:
    """Degrees and metres to places in the axes of the earth, n x 3."""
    a, b = np.radians(latitude), np.radians(longitude)
    e = F * (2 - F)
    n = A / np.sqrt(1 - e * np.sin(a) ** 2)
    return np.stack([(n + height) * np.cos(a) * np.cos(b), (n + height) * np.cos(a) * np.sin(b), (n * (1 - e) + height) * np.sin(a)], -1)


def to_local(latitude, longitude, height) -> np.ndarray:
    """Metres east, north and up from the first point, n x 3."""
    p = to_earth(np.asarray(latitude, float), np.asarray(longitude, float), np.asarray(height, float))
    a, b = math.radians(latitude[0]), math.radians(longitude[0])
    axes = np.array([[-math.sin(b), math.cos(b), 0],
                     [-math.sin(a) * math.cos(b), -math.sin(a) * math.sin(b), math.cos(a)],
                     [math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)]])  # fmt: skip
    return (p - p[0]) @ axes.T


def headings(track: np.ndarray, base: float = 0.5) -> np.ndarray:
    """Heading of a robot that only drives forward, from its own track: direction over half a metre to both sides."""
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(track[:, :2], axis=0).T))]
    if way[-1] < 2 * base:
        return np.full(len(track), np.nan)
    at = lambda w: np.stack([np.interp(w, way, track[:, k]) for k in (0, 1)], 1)  # noqa: E731
    middle = np.clip(way, base, way[-1] - base)
    step = at(middle + base) - at(middle - base)
    return np.arctan2(step[:, 1], step[:, 0])


def rows_of(fixes: list[tuple], antenna) -> tuple[list[str], list[list]]:
    """Table for the csv. fixes: time, latitude, longitude, height, status, variances east, north, up."""
    f = np.array(sorted(q for q in fixes if all(map(math.isfinite, q[1:4]))), float).reshape(-1, 8)
    if not len(f):
        return COLUMNS, []
    track = to_local(f[:, 1], f[:, 2], f[:, 3])
    head, more = list(COLUMNS), np.zeros((len(f), 0))
    if antenna is not None:
        x, y, z = map(float, antenna)
        turn = headings(track)
        if np.isfinite(turn).all():
            c, s = np.cos(turn), np.sin(turn)
            more = track - np.stack([c * x - s * y, s * x + c * y, np.full(len(f), z)], 1)
            head += MIDDLE
    accuracy = np.sqrt(np.clip(f[:, 5:8], 0, None))
    table = np.c_[f[:, 0], track, f[:, 4], accuracy, more]
    return head, [[f"{r[0]:.3f}", *(f"{v:.3f}" for v in r[1:4]), int(r[4]), *(f"{v:.3f}" for v in r[5:])] for r in table]


def read_fixes(bag: Path) -> list[tuple]:
    """The NavSatFix messages of the topic that has most of them."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import NavSatFix

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    kinds = {t.name: t.type for t in reader.get_all_topics_and_types()}
    found: dict[str, list[tuple]] = {name: [] for name, kind in kinds.items() if kind == FIX}
    while reader.has_next():
        name, raw, at = reader.read_next()
        if name in found:
            x = deserialize_message(raw, NavSatFix)
            c = x.position_covariance
            stamp = x.header.stamp.sec + x.header.stamp.nanosec * 1e-9 or at * 1e-9
            found[name].append((stamp, x.latitude, x.longitude, x.altitude, x.status.status, c[0], c[4], c[8]))
    return max(found.values(), key=len, default=[])


def write_track(bag: Path, file: Path, antenna=None) -> str:
    """Writes track_local.csv. Returns one line about it, without any position."""
    head, rows = rows_of(read_fixes(bag), antenna)
    if not rows:
        return "no positions from the satellite receiver"
    with open(file, "w", newline="") as out:
        table = csv.writer(out)
        table.writerow(head)
        table.writerows(rows)
    fixed = sum(rtk_state(r[4], float(r[5]), float(r[6])) == "RTK fixed" for r in rows)
    return f"{len(rows)} satellite positions, RTK fixed in {100 * fixed / len(rows):.0f} %"


def rtk_state(status: int, east: float, north: float) -> str:
    """In words. status: NavSatStatus, 2 is what receivers send with RTK. Fixed means centimetres."""
    if status < 0:
        return "no position"
    if status == 2:
        return "RTK fixed" if 0 < max(east, north) <= 0.05 else "RTK, but not fixed"
    return "position without RTK"
