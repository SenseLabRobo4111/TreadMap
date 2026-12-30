"""Satellite positions: which topics belong to the receiver, metres instead of positions, place of the antenna."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from treadmap_robot.satellite import COLUMNS, outside_pattern, rows_of, rtk_state, satellite_topics, to_local


def test_topics_by_name_and_by_kind():
    topics = [("/imu/data_raw", ["sensor_msgs/msg/Imu"]), ("/RTK/state", ["std_msgs/msg/String"]), ("/position", ["sensor_msgs/msg/NavSatFix"]),
              ("/ublox/rtcm", ["rtcm_msgs/msg/Message"]), ("/chassis/velocity", ["geometry_msgs/msg/TwistStamped"]), ("/lidar/points", ["sensor_msgs/msg/PointCloud2"])]  # fmt: skip
    found = satellite_topics(topics)
    assert set(found) == {"/RTK/state", "/position", "/ublox/rtcm"}
    out = re.compile(outside_pattern("(.*)(gps|gnss|rtk|navsat|fix)(.*)", found))
    assert all(out.search(n) for n in found) and not any(out.search(n) for n, _ in topics if n not in found)
    assert not out.search("/position_of_something_else")


def test_metres_east_and_north():
    # one second of latitude is 30.72 m at 10 degrees north, one second of longitude 30.45 m
    p = to_local([10.0, 10.0 + 1 / 3600, 10.0], [-30.0, -30.0, -30.0 + 1 / 3600], [5.0, 5.0, 7.0])
    assert p[0] == pytest.approx([0, 0, 0]) and p[1][:2] == pytest.approx([0, 30.72], abs=0.02)
    assert p[2] == pytest.approx([30.46, 0, 2.0], abs=0.02)


def test_the_table_holds_no_position_and_moves_the_antenna_to_the_middle():
    n = 200
    east, north = np.linspace(0, 10, n), np.zeros(n)  # drives to the east, antenna 0.3 m behind the middle
    fixes = [(100 + 0.1 * k, 10.0 + north[k] / 110608.0, -30.0 + (east[k] - 0.3) / 109639.0, 50.6, 2, 1e-4, 1e-4, 4e-4) for k in range(n)]
    head, rows = rows_of(fixes, None)
    assert head == COLUMNS and len(rows) == n and rows[0][1:5] == ["0.000", "0.000", "0.000", 2] and rows[0][5] == "0.010"
    text = " ".join(str(v) for r in rows for v in r[1:])
    assert "10.0" not in [v for r in rows for v in map(str, r[2:3])] and "-30" not in text and "50.6" not in text
    head, rows = rows_of(fixes, [-0.3, 0.0, 0.6])
    assert head[-3:] == ["middle_east_m", "middle_north_m", "middle_up_m"]
    assert float(rows[0][-3]) == pytest.approx(0.3, abs=0.01) and float(rows[-1][-3]) == pytest.approx(10.3, abs=0.02)
    assert rows_of([], None) == (COLUMNS, []) and rows_of(fixes[:3], [-0.3, 0, 0.6])[0] == COLUMNS  # it has not moved


def test_state_in_words():
    assert rtk_state(2, 0.01, 0.02) == "RTK fixed" and rtk_state(2, 0.4, 0.3) == "RTK, but not fixed"
    assert rtk_state(0, 2.0, 2.0) == "position without RTK" and rtk_state(-1, 0, 0) == "no position"
