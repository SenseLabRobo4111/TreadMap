"""Every rule of the guard alone, without ROS. Time is given by the test, 50 decisions per second as on the robot."""

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from treadmap_robot.guard import REASONS, Guard, Order, solid_ahead
from treadmap_robot.settings import Settings

S = Settings()
STEP = 0.02


def scan(boxes=(), ground=True, share=1.0, seed=0):
    """A scan of the lidar: 32 beams from -16 to +15 degrees, a reading every 0.18 degrees.

    boxes: (x0, x1, y0, y1, z0, z1) in vehicle axes. share: part of the beams that a box gives back, the others go
    through as in grass.
    """
    side = np.radians(np.arange(0, 360, 0.18))
    height = np.radians(np.arange(-16, 16))
    a, e = np.meshgrid(side, height)
    beam = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    way = beam @ S.lidar[:3, :3].T  # in vehicle axes
    start = S.lidar[:3, 3]
    reach = np.full(len(way), np.inf)
    if ground:
        down = way[:, 2] < -1e-3
        reach[down] = -start[2] / way[down, 2]
    random_ = np.random.default_rng(seed)
    for x0, x1, y0, y1, z0, z1 in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (np.array([x0, y0, z0]) - start) / way, (np.array([x1, y1, z1]) - start) / way
        near, far = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
        hit = (near < far) & (near > 0) & (near < reach) & (random_.random(len(way)) < share)
        reach[hit] = near[hit]
    keep = reach < 60
    return (beam[keep] * reach[keep, None]).astype(np.float32)


FREE = scan()
LEVEL = S.imu.T @ np.array([0, 0, 9.81])


class Rig:
    """A guard with everything in order. Values can be changed to see what happens."""

    def __init__(self, **changes):
        self.g, self.now = Guard(Settings(**changes)), 100.0
        self.held, self.speed, self.turn, self.age = True, 0.4, 0.0, 0.1
        self.fine, self.push, self.tracks, self.points = True, LEVEL, 0.0, FREE
        self.quiet = set()  # what does not arrive
        self.n = 0

    def step(self):
        g, now = self.g, self.now
        g.take_imu(now, now, np.zeros(3), self.push) if "imu" not in self.quiet else None
        g.take_tracks(now, now, self.tracks) if "tracks" not in self.quiet else None
        if self.n % 5 == 0 and "lidar" not in self.quiet:
            g.take_lidar(now, now, self.points)
        if "button" not in self.quiet:
            g.take_button(now, self.held)
        if "planner" not in self.quiet:
            g.take_command(now, self.speed, self.turn, self.age, "A1")
        if "network" not in self.quiet:
            g.take_network(now, self.fine)
        answer = g.decide(now)
        self.now += STEP
        self.n += 1
        return answer

    def run(self, seconds):
        for _ in range(round(seconds / STEP)):
            answer = self.step()
        return answer

    def until_stop(self, longest=3.0):
        """Seconds until the robot gets zero, and the reason."""
        for k in range(round(longest / STEP)):
            answer = self.step()
            if not answer.passes:
                assert answer.speed == 0 and answer.turn == 0
                return k * STEP, answer.reason
        return math.inf, ""


def driving(**changes):
    r = Rig(**changes)
    r.held = False
    r.g.open(r.now, Order("A1", [(20.0, 2.0)], 3.0, 60.0))
    r.run(0.3)
    r.held = True
    answer = r.run(1.5)
    assert answer.passes and answer.speed == pytest.approx(0.4)
    return r


def test_the_first_answer_is_no():
    a = Guard(Settings()).decide(0.0)
    assert not a.passes and a.speed == 0 and a.turn == 0


def test_nothing_passes_without_an_open_drive():
    r = Rig()
    for _ in range(100):
        a = r.step()
        assert not a.passes and a.speed == 0
    assert a.reason == "no drive"


def test_speeds_up_gently_and_keeps_the_curve():
    r = Rig()
    r.held, r.turn = False, 0.2
    r.g.open(r.now, Order("A1", [(20.0, 2.0)], 3.0, 60.0))
    r.run(0.3)
    r.held, before = True, 0.0
    for _ in range(80):
        a = r.step()
        assert a.speed - before <= S.guard.speed_up * STEP + 1e-9
        assert a.turn == pytest.approx(a.speed * 0.5)
        before = a.speed
    assert a.speed == pytest.approx(0.4)


@pytest.mark.parametrize(
    "quiet, reason, longest",
    [
        ("network", "network", 0.35),
        ("planner", "planner silent", 0.30),
        ("button", "button", 0.30),
        ("imu", "imu silent", 0.35),
        ("tracks", "tracks silent", 0.35),
        ("lidar", "lidar silent", 0.45),
    ],
)
def test_a_lost_topic_stops_within_half_a_second(quiet, reason, longest):
    r = driving()
    r.quiet.add(quiet)
    after, why = r.until_stop()
    assert why == reason and after <= longest < 0.5
    r.quiet.clear()  # it comes back, but the robot waits for the person
    assert all(not r.step().passes for _ in range(100)) or quiet == "button"


def test_a_dead_network_stops_at_once():
    r = driving()
    r.fine = False
    assert r.until_stop() == (0.0, "network")


def test_an_old_plan_stops_after_one_second():
    r = driving()
    r.age, start = 0.0, r.now
    for _ in range(100):
        r.age = r.now - start  # the planner goes on sending, but does not choose any more
        a = r.step()
        if not a.passes:
            break
    assert a.reason == "plan old" and 0.98 <= r.now - STEP - start <= 1.05


def test_the_button_stops_at_once_and_starts_again():
    r = driving()
    r.held = False
    assert r.until_stop() == (0.0, "button")
    r.run(0.5)
    r.held = True
    assert r.run(0.1).passes


def test_after_a_stop_the_button_has_to_be_pressed_anew():
    r = driving()
    r.fine = False
    r.run(0.1)
    r.fine = True
    a = r.run(2.0)
    assert not a.passes and a.reason == "button again"
    r.held = False
    r.run(0.1)
    r.held = True
    assert r.run(0.1).passes


def test_a_button_that_is_held_from_the_beginning_does_not_count():
    r = Rig()
    r.run(0.3)
    r.g.open(r.now, Order("A1", [(20.0, 2.0)], 3.0, 60.0))
    assert not r.run(2.0).passes


@pytest.mark.parametrize("roll, pitch, stops", [(20, 0, False), (0, 20, False), (28, 0, True), (0, -28, True)])
def test_tilt(roll, pitch, stops):
    r = driving()
    a, b = math.radians(roll), math.radians(pitch)
    r.push = S.imu.T @ (9.81 * np.array([math.sin(b), math.sin(a) * math.cos(b), math.cos(a) * math.cos(b)]))
    after, why = r.until_stop(12.0)
    assert (why == "tilt") == stops


def test_a_fast_tilt_is_seen_by_the_gyroscope():
    r = driving()
    rate = math.radians(60)
    turned = 0.0
    for _ in range(60):
        turned += rate * STEP
        r.push = S.imu.T @ (9.81 * np.array([0, math.sin(turned), math.cos(turned)]))
        r.quiet.add("imu")
        r.g.take_imu(r.now, r.now, S.imu.T @ np.array([rate, 0, 0]), r.push)
        a = r.step()
        if not a.passes:
            break
    assert a.reason == "tilt" and 25 <= math.degrees(turned) <= 30


@pytest.mark.parametrize(
    "box, reason",
    [
        ((0.90, 1.20, -0.15, 0.15, 0.0, 0.45), "solid ahead"),  # stone of 45 cm, 0.5 m in front
        ((0.95, 1.15, -0.10, 0.10, 0.0, 2.00), "solid ahead"),  # trunk
        ((0.85, 1.05, 0.15, 0.55, 0.0, 1.70), "solid ahead"),  # leg of a person, half in the way
        ((1.60, 1.90, -0.15, 0.15, 0.0, 0.45), ""),  # still far away
        ((0.70, 1.20, 0.45, 0.80, 0.0, 1.50), ""),  # beside the way
        ((0.70, 1.20, -0.30, 0.30, 0.0, 0.10), ""),  # a step of 10 cm, the robot climbs it and the lidar cannot see it
        ((0.70, 1.20, -0.30, 0.30, 0.75, 1.50), ""),  # branches above the robot
    ],
)
def test_solid_things(box, reason):
    r = driving()
    r.points = scan([box])
    assert r.until_stop(1.0)[1] == reason


def test_grass_does_not_stop_but_a_wall_behind_it_does():
    grass = scan([(0.6, 2.0, -0.4, 0.4, 0.0, 0.40)], share=0.25)
    distance, points = solid_ahead(grass, S)
    assert math.isinf(distance) and points > 100
    both = scan([(0.6, 0.7, -0.4, 0.4, 0.0, 0.40)], share=0.25), scan([(0.95, 1.2, -0.4, 0.4, 0.0, 1.5)])
    assert solid_ahead(both[1], S)[0] == pytest.approx(0.55, abs=0.03)


def test_the_zone_follows_the_commanded_curve():
    left = scan([(0.70, 0.85, 0.40, 0.60, 0.0, 1.5)])
    assert math.isinf(solid_ahead(left, S, 0.0)[0])
    assert solid_ahead(left, S, 0.5)[0] < 0.6
    assert math.isinf(solid_ahead(left, S, -0.5)[0])
    right = scan([(0.70, 0.85, -0.60, -0.40, 0.0, 1.5)])
    assert math.isinf(solid_ahead(right, S, 0.5)[0])
    assert solid_ahead(right, S, -0.5)[0] < 0.6


def test_a_blind_lidar_stops():
    r = driving()
    r.points = FREE[:500]
    assert r.until_stop()[1] == "lidar blind"


def test_a_sensor_that_repeats_itself_counts_as_silent():
    r = driving()
    r.quiet.add("tracks")
    stamp = r.now
    r.g.take_tracks(r.now, stamp, 0.4)
    for _ in range(40):
        r.g.take_tracks(r.now, stamp, 0.4)
        a = r.step()
    assert a.reason == "tracks silent"


def test_corridor_and_time():
    r = driving()
    r.tracks = 0.45
    after, why = r.until_stop(80.0)
    assert why == "corridor" and r.g.place[0] == pytest.approx(23.0, abs=0.1)
    r = driving()
    after, why = r.until_stop(80.0)
    assert why == "time" and after == pytest.approx(58.5, abs=0.3)


def test_the_robot_leaves_the_corridor_sideways():
    r = driving()
    r.tracks, r.quiet = 0.45, {"imu"}
    for _ in range(3000):
        rate = 0.3 if r.g.heading < 1.4 else 0.0
        r.g.take_imu(r.now, r.now, S.imu.T @ np.array([0, 0, rate]), LEVEL)
        a = r.step()
        if not a.passes:
            break
    assert a.reason == "corridor" and r.g.place[1] == pytest.approx(3.0, abs=0.05)


def test_emergency_stays_until_a_new_drive():
    r = driving()
    r.g.take_emergency()
    assert r.until_stop() == (0.0, "emergency")
    for held in (False, True, False, True):
        r.held = held
        assert r.run(0.5).reason == "emergency"
    r.g.open(r.now, Order("A1", [(20.0, 2.0)], 3.0, 60.0))
    r.held = False
    r.run(0.2)
    r.held = True
    assert r.run(0.2).passes


def test_another_sender_stops():
    r = driving()
    r.g.take_senders(["/teleop"])
    assert r.until_stop() == (0.0, "two senders")


@pytest.mark.parametrize(
    "speed, turn", [(math.nan, 0), (0.4, math.nan), (math.inf, 0), (0.8, 0), (-0.2, 0), (0.4, 1.5), (0.4, -math.inf)]
)
def test_nonsense_does_not_pass(speed, turn):
    r = driving()
    r.speed, r.turn = speed, turn
    after, why = r.until_stop()
    assert after == 0.0 and why == "bad command"


def test_a_plan_of_another_drive_does_not_pass():
    r = driving()
    r.g.open(r.now, Order("A2", [(20.0, 2.0)], 3.0, 60.0))
    r.held = False
    r.run(0.2)
    r.held = True
    assert r.run(0.5).reason == "planner silent"


def test_too_fast():
    r = driving()
    r.tracks = 0.9
    assert r.until_stop()[1] == "too fast"


def test_never_drives_when_anything_is_wrong():
    """Twenty thousand random moments: a command passes only if every single condition is true."""
    dice, passed = random.Random(1), 0
    r = Rig()
    far, wall = FREE, scan([(0.8, 1.0, -0.3, 0.3, 0.0, 1.2)])
    for k in range(20000):
        if k % 400 == 0:
            r.g.open(r.now, Order("A1", [(20.0, 2.0)], 3.0, 60.0))
        if k % 50 == 0:  # new conditions once a second
            good = dice.random() < 0.6
            bad = lambda p: not good and dice.random() < p  # noqa: E731
            r.quiet = {q for q in ("imu", "tracks", "lidar", "button", "planner", "network") if bad(0.1)}
            r.fine, r.points = not bad(0.2), wall if bad(0.2) else far
            r.age = 1.5 if bad(0.2) else 0.2
            r.speed = dice.choice([0.7, -0.1, math.nan]) if bad(0.2) else 0.4
            r.g.take_senders(["/x"] if bad(0.1) else [])
            r.held = dice.random() < 0.8
        a = r.step()
        now, g = r.now - STEP, r.g
        fine = (
            r.held and g.held and now - g.held_at <= 0.25 and now - g.imu_at <= 0.30 and now - g.tracks_at <= 0.30
            and now - g.lidar_at <= 0.35 and g.solid > 0.6 and r.fine and now - g.network_at <= 0.30
            and now - g.command_at <= 0.25 and r.age <= 1.0 and 0 <= r.speed <= 0.5 and not g.senders
        ) if not r.quiet else True  # fmt: skip
        if a.passes:
            passed += 1
            assert fine and r.held and g.solid > 0.6 and not g.senders, (k, r.quiet, a)
            assert 0 <= a.speed <= 0.5
        else:
            assert a.speed == 0 and a.turn == 0 and a.reason in REASONS
    assert passed > 2000


def test_the_corridor_of_a_route_goes_along_its_points():
    order = Order("A1", [(8.0, 1.5), (15.0, -2.0), (24.0, 0.0)], 2.0, 60.0)
    inside = lambda a, b: order.inside(a, b, 1.5, 3.0)  # noqa: E731
    assert inside(0, 0) and inside(8, 1.5) and inside(11.5, -0.2) and inside(24, 1.9) and inside(-1.5, 0)
    assert not inside(8, 3.8) and not inside(15, 0.6) and not inside(26.5, 0) and not inside(-2.5, 0)
    square = Order("A1", [(10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], 2.0, 60.0)  # around a pond
    assert square.inside(11, 5, 1.5, 3) and square.inside(2, 11, 1.5, 3) and not square.inside(5, 5, 1.5, 3)


def test_leaving_the_corridor_of_a_route_stops():
    r = Rig()
    r.held = False
    r.g.open(r.now, Order("A1", [(6.0, 0.0), (6.0, 8.0)], 1.5, 60.0))
    r.run(0.3)
    r.held, r.tracks = True, 0.45
    after, why = r.until_stop(60.0)
    assert why == "corridor" and r.g.place[0] == pytest.approx(7.5, abs=0.1)
