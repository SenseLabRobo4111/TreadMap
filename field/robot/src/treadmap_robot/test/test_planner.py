"""The planner alone, without ROS. Ground with known answers, and the choices of the frozen planner of the simulation."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from treadmap_robot import ground as G
from treadmap_robot.planner import (WARTHOG, WARTHOG_RULES, Feet, Plan, Planner, Task, bunker, candidates, choose, follow,
                                    stand_costs, with_limits)  # fmt: skip
from treadmap_robot.planner_node import Driver
from treadmap_robot.settings import Settings

S = Settings()
BODY, RULES = bunker(S)
N, CELL = RULES.map.cells, RULES.map.cell
X, Y = np.meshgrid((np.arange(N) + 0.5) * CELL, (np.arange(N) + 0.5) * CELL, indexing="ij")
HERE = np.array([N * CELL / 2 + 0.03] * 2)  # the robot stands in the middle of the map, not on the border of a cell
STRAIGHT = np.array([[0.0, RULES.split, 0.0]])


def values(ground, heading=0.0, sinkage=0.0):
    lines = follow(0.0, STRAIGHT, RULES)
    hard = G.stands_out(ground.astype(np.float32), RULES.sharp)
    return Feet(BODY, RULES).values(lines, ground.astype(np.float32), np.zeros(2), HERE, heading, sinkage, hard)[0]


def test_a_slope_gives_its_angle():
    slope = np.tan(np.radians(8)) * (Y - HERE[1])
    roll, pitch, step, above = values(slope).max(0)
    edge = CELL / 2 * np.tan(np.radians(8))  # a cell has one height, on a slope its border lies this much higher
    assert roll == pytest.approx(8, abs=0.05) and pitch < 0.05 and step < 1e-3 and above < 2 * edge
    roll, pitch, step, above = values(slope, np.pi / 2).max(0)
    assert pitch == pytest.approx(8, abs=0.05) and roll < 0.05 and step < 1e-3 and above < 2 * edge


def test_a_stone_blocks_the_straight_way():
    stone = np.where((np.abs(X - HERE[0] - 3) < 0.15) & (np.abs(Y - HERE[1]) < 0.15), 0.25, 0.0).astype(np.float32)
    task = Task(np.array([20.0, 0.0]), 3.0)
    ways = candidates(RULES, None)
    costs, lines = stand_costs(Feet(BODY, RULES), stone, np.zeros(2), HERE, 0.0, 0.0, ways, 0.0)
    c = choose(RULES, task, costs, lines, ways, False, np.zeros(2), 0.0)
    middle = int(np.flatnonzero((ways[:, 0] == 0) & (ways[:, 2] == 0))[0])
    assert costs[middle].max() > 1 and c.worst < 1 and c.free == RULES.reach
    assert abs(c.line[:, 1]).max() > 0.4  # it goes around


def test_sinkage_brings_hard_things_closer_to_the_belly():
    stone = np.where((np.abs(X - HERE[0] - 3) < 0.15) & (np.abs(Y - HERE[1]) < 0.15), 0.06, 0.0)
    assert values(stone).max(0)[3] < BODY.clearance < values(stone, sinkage=0.04).max(0)[3]


def test_with_free_ground_it_drives_to_the_goal():
    flat, task = np.zeros((N, N), np.float32), Task(np.array([15.0, 4.0]), 6.0)
    p, place, heading, way, bend = Planner(BODY, RULES, task), np.zeros(2), 0.0, 0.0, 0.0
    while way < 30 and np.hypot(*(task.goal - place)) > 0.5:
        c, _, _ = p.decide(flat, np.zeros(2), 0.0, HERE, 0.0, way, place, heading, bend)
        bend = c.bend
        for _ in range(3):
            heading += 0.1 * bend
            place = place + 0.1 * np.array([np.cos(heading), np.sin(heading)])
            way += 0.1
    assert way < 18


def test_the_corridor_is_a_wall():
    flat, task = np.zeros((N, N), np.float32), Task(np.array([15.0, 0.0]), 1.5)
    ways = candidates(RULES, None)
    costs, lines = stand_costs(Feet(BODY, RULES), flat, np.zeros(2), HERE, 0.0, 0.0, ways, 0.0)
    c = choose(RULES, task, costs, lines, ways, False, np.array([5.0, 0.9]), 0.4)
    assert c.line[:, 1].max() < 1.5 - RULES.corridor_side + 0.05 and c.bend < 0


def test_plan_goes_on_after_its_first_part():
    p = Plan(0.4, 1.0, -0.2)
    assert p.after(0.6, RULES).row == pytest.approx([0.4, 0.4, -0.2])
    assert p.after(1.2, RULES).row == pytest.approx([-0.2, RULES.split, -0.2])


def test_raster_with_and_without_compiler():
    if G.CODE is None:
        pytest.skip("no compiler")
    r = np.random.default_rng(0)
    depth = np.abs(3 + r.normal(0, 0.2, (320, 512)) + np.linspace(2, -1, 320)[:, None])
    depth[r.random(depth.shape) < 0.02] = np.nan
    lens = np.array([[484.6, 0, 262.6], [0, 484.6, 146.9], [0, 0, 1]])
    size = RULES.map
    a, b = G.points(depth, lens, S.camera, size), G.points_numpy(depth.astype(np.float32), lens, S.camera, size)
    assert len(a) == len(b)
    half = np.array([0, N * CELL / 2, 0], np.float32)
    assert np.allclose(G.cells(a + half, size), G.cells_numpy(b + half, size), equal_nan=True, atol=1e-5)


def test_same_choices_as_the_frozen_planner():
    """golden_planner.npz was made with the frozen program itself."""
    file = Path(__file__).with_name("golden_planner.npz")
    if not file.exists():
        pytest.skip("no file")
    z = dict(np.load(file))  # 13 depth maps of TreadMap on the public example drive
    z["depth"] = np.repeat(np.repeat(z["depth"], 4, 1), 4, 2).astype(np.float32)
    for name, body, rules in (("warthog", WARTHOG, WARTHOG_RULES), ("bunker", BODY, RULES)):
        half = z["half"]
        p, m = Planner(body, rules, Task(z["goal"], float(half))), G.GroundMap(rules.map)
        for i in range(len(z["depth"])):
            m.see(z["depth"][i], z["lens"], z["camera"], z["attitude"][i], z["place"][i], z["way"][i], z["sinkage"][i])
            ground, corner, sinkage = m.joined(z["place"][i])
            yaw = np.arctan2(z["attitude"][i][1, 0], z["attitude"][i][0, 0])
            c, _, _ = p.decide(ground, corner, sinkage, z["place"][i], yaw, z["way"][i], z["course"][i], z["heading"][i], z[name + "_now"][i])
            assert c.way == z[name + "_pick"][i], (name, i)
            assert np.abs(c.price - z[name + "_price"][i][: len(c.price)]).max() < 1e-3


def message(way=10.0, **changes):
    ways = candidates(RULES, None)
    d = dict(run="A1", net="x", way=way, ahead=8.0, left=0.0, heading=0.0, now=0.0, ways=ways.tolist(), stays=False,
             costs=np.zeros((len(ways), 48)).tolist(), image_number=7, image_way=way)  # fmt: skip
    return dict(d, **changes)


def test_the_driver_runs_up_straight_then_chooses_then_arrives():
    d = Driver(S)
    assert d.command(0.0)["speed"] == 0
    d.open("A1", [(20.0, 1.0)], 3.0)
    d.ways(message(run="B9"), 1.0)
    assert d.command(1.0)["speed"] == 0  # a message of another drive changes nothing
    d.ways(message(way=1.0, ahead=1.0, left=0.2, heading=0.05), 1.0)
    c = d.command(1.0)
    assert c["state"] == "run-up" and c["speed"] == S.planner.speed and c["turn"] < 0 and c["row"] is None
    d.ways(message(), 2.0)
    c = d.command(2.5)
    assert c["state"] == "drives" and c["age"] == pytest.approx(0.5) and len(c["row"]) == 3
    d.ways(message(ahead=19.6, left=0.9, way=20.0), 3.0)
    assert d.command(3.0)["state"] == "arrived" and d.command(3.0)["speed"] == 0
    d.ways(message(), 4.0)
    assert d.command(4.0)["speed"] == 0  # it stays there


def test_the_driver_is_slow_in_front_of_blocked_ground_and_turns_smoothly():
    d = Driver(S)
    d.open("A1", [(20.0, 1.0)], 3.0)
    d.ways(message(costs=np.full((78, 48), 2.0).tolist()), 1.0)
    assert d.command(1.0)["speed"] == S.planner.slow
    d.ways(message(left=2.0, heading=0.0), 1.2)
    before = 0.0
    for k in range(20):
        turn = d.command(1.2 + 0.05 * k)["turn"]
        assert abs(turn - before) <= S.planner.turn_change / S.planner.rate + 1e-6 or k == 0
        before = turn
    assert abs(before) <= S.guard.largest_turn


def test_every_speed_and_turn_is_allowed_by_the_guard():
    d = Driver(S)
    assert S.planner.speed <= S.guard.largest_speed
    assert S.planner.speed / S.vehicle.tracks_over_true_way * 6 * RULES.bend <= S.guard.largest_turn
    assert d.command(0.0)["age"] >= 1e6 or os.environ.get("X")


def test_the_driver_stops_when_it_has_passed_close_to_the_goal():
    d = Driver(S)
    d.open("A1", [(20.0, 1.0)], 3.0)
    for ahead, state in ((19.0, "drives"), (19.9, "drives"), (20.5, "arrived")):  # 0.8 m beside the goal
        d.ways(message(ahead=ahead, left=0.2, way=ahead), 1.0)
        assert d.command(1.0)["state"] == state


def test_a_route_with_one_goal_and_with_points():
    d = Driver(S)
    d.open("A1", [(8.0, 1.5), (15.0, -2.0), (24.0, 0.0)], 3.0)
    assert not d.task.last and d.task.route.shape == (4, 2)
    at = lambda a, b, way: d.ways(message(ahead=a, left=b, way=way), 1.0)  # noqa: E731
    at(5.0, 0.5, 5.0)
    assert d.at == 1 and d.command(1.0)["state"] == "drives" and d.command(1.0)["speed"] == S.planner.speed
    at(7.0, 0.8, 7.0)  # 1.2 m from the first point: heads for the second
    assert d.at == 2 and list(d.task.goal) == [15.0, -2.0]
    at(17.0, -0.2, 17.5)  # it has passed the second point 2.7 m beside it
    assert d.at == 3 and d.task.last
    at(22.0, 0.0, 24.0)
    assert 85 < d.command(1.0)["reached"] < 95 and d.command(1.0)["state"] == "drives"
    at(23.7, 0.1, 25.7)
    assert d.command(1.0)["state"] == "arrived"


def test_the_corridor_follows_the_route():
    route = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    task = Task(np.array([10.0, 10.0]), 2.0, route)
    x, y = np.array([5.0, 10.0, 5.0, 12.5]), np.array([1.0, 5.0, 5.0, 5.0])
    assert np.allclose(task.aside(x, y), [1.0, 0.0, 5.0, 2.5])


def test_it_looks_at_the_ground_behind_a_point_in_between():
    stone = np.where((np.abs(X - HERE[0] - 3.5) < 0.2) & (np.abs(Y - HERE[1]) < 0.2), 0.3, 0.0).astype(np.float32)
    ways = candidates(RULES, None)
    costs, lines = stand_costs(Feet(BODY, RULES), stone, np.zeros(2), HERE, 0.0, 0.0, ways, 0.0)
    route = np.array([[0.0, 0.0], [2.0, 0.0], [20.0, 0.0]])
    c = choose(RULES, Task(np.array([2.0, 0.0]), 3.0, route, last=False), costs, lines, ways, False, np.zeros(2), 0.0)
    assert c.worst < 1  # the straight way hits the stone 1.5 m behind the point
    c = choose(RULES, Task(np.array([2.0, 0.0]), 3.0, None, last=True), costs, lines, ways, False, np.zeros(2), 0.0)
    assert abs(c.bend) < 0.1  # as in the simulation, nothing behind the goal counts


def test_the_driver_waits_for_a_slow_network_and_goes_on_by_itself():
    d = Driver(S)
    d.open("A1", [(20.0, 1.0)], 3.0)
    speeds = []
    for behind in (0.3, 1.0, 1.25, 1.5, 1.9, 0.4):
        d.ways(message(way=10.0, image_way=10.0 - behind, image_number=int(10 * behind), image_time=100.0), 1.0, 100.8)
        speeds.append(d.command(1.0)["speed"])
        assert d.command(1.0)["state"] == ("waits for the network" if behind >= 1.5 else "drives")
    assert speeds[:2] == [S.planner.speed] * 2 and speeds[2] == pytest.approx(S.planner.speed / 2)
    assert speeds[3:5] == [0.0, 0.0] and speeds[5] == S.planner.speed
    assert d.command(1.0)["delay"] == pytest.approx(0.8) and d.command(1.0)["age"] == 0.0  # it waits with a fresh plan


def test_the_block_for_the_jetson(tmp_path):
    text = (Path(__file__).resolve().parents[1] / "config/robot.yaml").read_text()
    start = text.index("#instead:")
    file = tmp_path / "robot.yaml"
    file.write_text(text[:start] + "\n".join(row[1:] if row.startswith("#") else row for row in text[start:].split("\n")))
    slow = Settings(file)
    assert (slow.planner.speed, slow.eye.longest_computing, slow.eye.stream_waiting) == (0.25, 8.0, 1)
    assert slow.guard.tilt == S.guard.tilt and S.planner.speed == 0.45


def test_the_map_is_read_while_it_grows():
    """The network adds maps in one thread, the ways are judged in another one."""
    import threading

    m, seen, faults = G.GroundMap(RULES.map), [], []
    depth, lens = np.full((20, 32), 3.0, np.float32), np.array([[30.0, 0, 16], [0, 30, 10], [0, 0, 1]])

    def read():
        try:
            while len(seen) < 100000 and not done.is_set():
                seen.append(m.joined(np.zeros(3))[0].shape)
        except RuntimeError as fault:
            faults.append(fault)

    done, reader = threading.Event(), threading.Thread(target=read)
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        reader.start()
        for k in range(300):
            m.see(depth, lens, S.camera, np.eye(3), np.array([0.25 * k, 0, 0]), 0.25 * k, 0.0)
    finally:
        done.set()
        reader.join()
        sys.setswitchinterval(old)
    assert not faults and len(seen) > 10 and len(m.maps) == 1 + int(RULES.map.back / 0.25)


def test_limits_have_a_veto():
    """TreadMap: free stands keep the cost of the traversability output, a stand over one of the four limits is blocked."""
    output, ground = np.array([[0.2, 0.9, 0.3, 1.7]]), np.array([[0.8, 0.1, 1.4, 1.2]])
    assert np.allclose(with_limits(output, ground), [[0.2, 0.9, 1.4, 1.7]])


def test_same_choices_as_the_planner_of_the_paper():
    """golden_risk.npz was made with the frozen program of the simulation, on made-up answers of the traversability output:
    five stones, two stretches of doubtful ground, places that no image has seen. 36 choices of one drive."""
    z = np.load(Path(__file__).with_name("golden_risk.npz"))
    task, plan = Task(z["goal"], float(z["half"])), None
    for i in range(len(z["pick"])):
        plan = plan.after(float(z["step"]), WARTHOG_RULES) if plan else None
        ways = candidates(WARTHOG_RULES, plan)
        lines, odds = follow(float(z["now"][i]), ways, WARTHOG_RULES), z["odds"][i][: len(ways)].astype(float)
        costs = np.where(np.isfinite(odds), 2 / (1 + np.exp(-np.nan_to_num(odds))), 0.0)
        c = choose(WARTHOG_RULES, task, costs, lines, ways, plan is not None, z["place"][i], float(z["heading"][i]), 4.0)
        assert c.way == z["pick"][i], i
        assert np.abs(c.price - z["price"][i][: len(ways)]).max() < 3e-3
        plan = Plan(*ways[c.way])


@pytest.mark.parametrize("chance, around", [(0.03, False), (0.9, True)])
def test_a_sure_stone_is_worth_a_detour(chance, around):
    """The same place straight ahead, once hardly doubtful and once almost surely blocked."""
    ways = candidates(RULES, None)
    lines = follow(0.0, ways, RULES)
    there = (np.abs(lines[0] - 2.5) < 0.5) & (np.abs(lines[1]) < 0.5)
    task = Task(np.array([20.0, 0.0]), 6.0)
    c = choose(RULES, task, np.where(there, 2 * chance, 0.01), lines, ways, False, np.zeros(2), 0.0, 4.0)
    assert there[c.way].any() != around and c.blocked == (int(there.any(1).sum()) if around else 0)


def test_doubtful_ground_is_better_than_a_sure_stone():
    """Left: a long stretch that is blocked with a chance of 55 %. Right: a row of stones, free ground before and behind it.
    The planner with limits counts blocked places and takes the stones, the one with probabilities does not."""
    ways = candidates(RULES, None)
    lines = follow(0.0, ways, RULES)
    costs = np.where(lines[1] > 0.02, 1.1, np.where(np.abs(lines[0] - 1.5) < 0.06, 2.0, 0.01))
    costs[:, :5] = 0.01
    d, rows = Driver(S), []
    d.open("A1", [(20.0, 0.0)], 6.0)
    for n, weight in enumerate((0.0, 4.0)):  # the eye names the price
        d.ways(message(costs=costs.tolist(), weight=weight, image_number=8 + n), 1.0 + n)
        rows.append(d.command(1.0 + n)["row"])
    assert rows[0][0] <= 0 < rows[1][0]
