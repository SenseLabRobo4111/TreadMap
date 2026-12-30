"""List of drives, questions, restart after a crash and report, without ROS and without the robot."""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from treadmap_robot.drives import RESULT, Drives, length_of, make_plan, read_points
from treadmap_robot.report import report, wilson

SITES = Path(__file__).resolve().parents[1] / "config/sites.yaml"
manager = pytest.importorskip("treadmap_robot.manager")


@pytest.fixture
def drives(tmp_path):
    d = Drives(tmp_path)
    d.make(SITES)
    return d


def line(row, **changes):
    out = dict({k: "" for k in RESULT}, run=row["run"], attempt=1, site=row["site"], block=row["block"], network=row["network"],
               clock="2027-01-15 10:00:00", route=row["route"], counts="yes", arrived="yes", hits="0", stuck="no", taken_over="0", to_goal_m="0.4",
               sinkage_cm="2.5", planner_end="arrived", driving_s="45", guard_stops="0", settings="abc")  # fmt: skip
    return dict(out, **changes)


def test_the_list_is_complete_and_random_inside_the_blocks():
    plan = make_plan(SITES)
    assert len(plan) == 27 and len({r["run"] for r in plan}) == 27
    assert set(Counter((r["network"], r["site"], r["route"]) for r in plan).values()) == {1}
    blocks = [tuple(r["network"] for r in plan[i : i + 3]) for i in range(0, 27, 3)]
    assert all(len(set(b)) == 3 for b in blocks) and len(set(blocks)) > 3
    assert plan == make_plan(SITES)  # the same list from the same number
    for i in range(0, 27, 3):  # all networks drive the same route in a block
        assert len({(r["route"], r["points"], r["site"], r["block"]) for r in plan[i : i + 3]}) == 1


def test_the_list_is_made_only_once(drives):
    with pytest.raises(SystemExit):
        drives.make(SITES)


def test_goes_on_after_a_restart(drives, tmp_path):
    first = drives.next("site1")
    drives.begin(dict(first, attempt=1))
    again = Drives(tmp_path)  # the computer was switched off
    assert again.running["run"] == first["run"] and again.next("site1")["run"] == first["run"]
    again.add(line(first, counts="no", why_not="battery"))
    again.end()
    assert Drives(tmp_path).next("site1")["run"] == first["run"] and Drives(tmp_path).attempts(first["run"]) == 1
    again.add(line(first))
    assert Drives(tmp_path).next("site1")["run"] != first["run"] and Drives(tmp_path).running is None


def test_a_line_that_was_cut_off_does_no_harm(drives, tmp_path):
    a = drives.next("site1")
    drives.add(line(a))
    with open(drives.result_file, "a") as file:
        file.write("2027-01-15 10:09:00,site1-A2,1,si")
    b = Drives(tmp_path)
    assert b.next("site1")["run"] == "site1-A2"
    b.add(line(b.next("site1")))
    assert {"site1-A1", "site1-A2"} <= b.done()


def test_remarks_with_commas_and_chinese_stay_whole(drives):
    a = drives.next("site2")
    drives.add(line(a, remark='left track, "slipped", 左侧打滑'))
    assert drives.results[0]["remark"] == 'left track, "slipped", 左侧打滑'


def test_the_questions_do_not_take_nonsense():
    facts = dict(planner_end="arrived", reached_percent=97, driving_s=40, largest_tilt=9, guard_stops=1, guard_reasons="1 x solid ahead")
    said = iter(["maybe", "y", "y", "many", "2", "n", "0", "0,4", "3 4", "a remark", "y"])
    a = manager.questions(facts, lambda text="": next(said))
    assert a == dict(counts="yes", why_not="", arrived="yes", hits="2", stuck="no", taken_over="0", to_goal_m="0.4",
                     sinkage_cm="3.5", remark="a remark")  # fmt: skip
    said = iter(["n", "", "battery empty", "n", "0", "n", "1", "9", "", "", "n"] + ["y", "n", "0", "n", "1", "9", "", "", "y"])
    a = manager.questions(facts, lambda text="": next(said))
    assert a["counts"] == "yes" and a["arrived"] == "no" and a["sinkage_cm"] == ""  # the second time counts


def test_report(drives):
    text = report(drives)
    assert "0 of 27 drives are done" in text
    for k, r in enumerate(drives.plan[:18]):
        good = r["network"] == "treadmap" or k % 5 == 0
        drives.add(line(r, arrived="yes" if good else "no", hits="0" if good else "1", to_goal_m="0.5" if good else "10",
                        guard_stops="0" if good else "2", guard_reasons="" if good else "1 x solid ahead + 1 x tilt",
                        reached_percent="98" if good else "50", standing_s="1", largest_tilt="8"))  # fmt: skip
    drives.add(line(drives.plan[19], counts="no", why_not="wrong start mark"))
    text = report(drives)
    assert "18 of 27 drives are done. 1 drives do not count." in text and "wrong start mark" in text
    assert "| 6 of 6 |" in text and "solid ahead" in text and "- tilt: " in text and "98 (98 to 98)" in text
    assert "only TreadMap arrived" in text and "points" in text
    with open(drives.result_file) as file:
        assert len(list(csv.DictReader(file))) == 19


def test_routes_with_one_goal_and_with_points(tmp_path):
    text = SITES.read_text().replace("A: {points: [[8.0, 1.5], [15.0, 4.0], [24.0, 4.0]]}", "A: {ahead: 20.0, left: 1.5}", 1)
    file = tmp_path / "sites.yaml"
    file.write_text(text)
    d = Drives(tmp_path)
    d.make(file)
    assert d.plan[0]["points"] == "20 1.5" and d.plan[3]["points"] == "8 0.5 / 16 -1 / 24 1"
    assert read_points(d.plan[3]["points"]) == [[8, 0.5], [16, -1], [24, 1]]
    assert length_of([[3, 4], [3, 10]]) == 11


def test_teach_changes_one_route_only(tmp_path):
    teach = pytest.importorskip("treadmap_robot.teach")
    file = tmp_path / "sites.yaml"
    file.write_text(SITES.read_text())
    teach.store(file, "site2", "B", [[7.123, 0.4], [14.0, -3.25]])
    old, new = SITES.read_text().split("\n"), file.read_text().split("\n")
    assert sum(a != b for a, b in zip(old, new)) == 1 and len(old) == len(new)
    teach.store(file, "site3", "D", [[9.0, 0.0]])  # a route that was not there
    rows = make_plan(file)
    assert {r["points"] for r in rows if r["site"] == "site2" and r["route"] == "B"} == {"7.1 0.4 / 14 -3.2"}
    assert {r["points"] for r in rows if r["route"] == "D"} == {"9 0"}


def test_real_time_of_a_drive():
    notes = [(0.1 * k, "plan", dict(state="waits for the network" if 40 <= k < 60 else "drives", image=k // 5, delay=0.2 + 0.01 * (k // 5))) for k in range(100)]
    notes += [(0.5 * k, "load", dict(gpu=80.0, memory=9000.0, power=None)) for k in range(20)]
    r = manager.real_time(notes, 0.0, 10.0)
    assert r["images_per_s"] == pytest.approx(1.9) and r["waited_percent"] == pytest.approx(20) and r["delay_s"] == pytest.approx(0.3)
    assert r["delay_95_s"] == pytest.approx(0.38, abs=0.01) and r["gpu_percent"] == 80 and "power_w" not in r
    assert manager.real_time(notes, None, None) == {}


def test_the_sequence_for_the_check_of_the_networks():
    from treadmap_robot.check import sequence

    images = sequence()
    assert len(images) == 13 and images[0]["image"].shape == (320, 512, 3) and images[-1]["way"] > 5
    assert set(images[-1]["reference"]) == {"treadmap", "pi3x", "mapanything"}
    assert all(d.shape == (160, 256) and np.isfinite(d).all() and d.min() > 0 for d in images[-1]["reference"].values())
    assert len(images[-1]["touched_back"]) == len(images[-1]["touched_depth"]) > 0


def test_wilson():
    low, high = wilson(20, 24)
    assert low == pytest.approx(64.1, abs=0.2) and high == pytest.approx(93.3, abs=0.2)
