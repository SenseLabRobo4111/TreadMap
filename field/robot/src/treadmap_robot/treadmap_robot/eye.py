"""The eye: images, inertial data and speed of the tracks go in, the costs of all ways in front of the robot come out.

It works in the same way for every network. Only the network itself is exchanged, and TreadMap gets the inputs that it
needs besides the image. No ROS in this file, eye_node.py connects it.

Three threads work side by side, so that nothing waits for the network:
    images   puts every image on the own path, keeps one per 0.05 m and takes one per 0.25 m as key image
    network  gives the key images to the network and lays its ground into the map
    ways     judges the ways from the present place, five times a second
If images come faster than they can be used, the old ones are dropped.
"""

from __future__ import annotations

import math
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass

import numpy as np

from .ground import GroundMap
from .images import SmallImages
from .ownpath import OwnPath
from .planner import Feet, Plan, bunker, candidates, stand_costs, with_limits
from .settings import Settings

FRESH = 3.0  # seconds after which the first image is taken anew while the robot still stands
WAITING = 12  # images that may wait for the own path


@dataclass
class Key:
    """A key image on the own path."""

    number: int
    time: float  # clock of the inertial unit
    attitude: np.ndarray
    place: np.ndarray
    way: float
    image: np.ndarray
    more: dict  # what TreadMap needs besides


class Eye:
    def __init__(self, settings: Settings, network, network_settings: dict, publish, log=print):
        """network: a NetProcess. publish(name, values): called for `ways` and `ground`, from other threads."""
        self.s, self.e, self.net, self.n = settings, settings.eye, network, network_settings
        self.publish, self.log = publish, log
        self.tread = network.name == "treadmap" or bool(network_settings.get("with_travel"))
        self.window = not self.tread  # Pi3X and MapAnything look at the last 12 key images
        self.body, self.rules = bunker(settings)
        self.feet = Feet(self.body, self.rules)
        fx, fy, cx, cy = settings.sensors.lens
        self.lens = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self.small = SmallImages(self.lens, np.zeros(5), tuple(settings.sensors.image_size))
        self.guard = threading.RLock()  # own path and counters
        self.new_image, self.new_key, self.new_ground = threading.Event(), threading.Event(), threading.Event()
        self.ended = False
        self.fault = ""
        self.run = ""
        self.clear()
        for work in (self.image_work, self.network_work, self.ways_work):
            threading.Thread(target=self.watch, args=(work,), daemon=True).start()

    def clear(self) -> None:
        """Forgets the last drive."""
        self.path = OwnPath(self.s.imu, self.s.vehicle.tracks_over_true_way)
        self.images: deque = deque(maxlen=WAITING)
        self.image_at, self.image_time = -math.inf, -math.inf
        self.ground = GroundMap(self.rules.map)
        self.plan: tuple[Plan, float] | None = None
        self.start_yaw: float | None = None
        self.seconds: dict[str, float] = {}
        self.memory = 0.0
        self.answers, self.fault = 0, ""
        self.newest: Key | None = None  # key image whose ground is finished
        self.sinkage = 0.0
        self.again()

    def again(self) -> None:
        """The first image is taken anew. The old ground stays until the new one is there."""
        self.kept_cell, self.kept_place, self.distance = -1, None, 0.0
        self.key_distance = -math.inf
        self.first_time = -math.inf
        self.keys: deque[Key] = deque()
        self.key_count = 0
        self.turn = getattr(self, "turn", 0) + 1  # work that belongs to an older start is thrown away
        self.waits_for_first = True
        self.reset_network = True
        self.travel = None
        if self.tread:
            from .travel import Travel

            self.travel = Travel(self.small.lens, self.s.camera, self.s.vehicle.half_track)

    # ------------------------------------------------------------------------------------------------- what arrives

    def open(self, run: str) -> None:
        with self.guard:
            self.run = run
            self.clear()

    def close(self) -> None:
        with self.guard:
            self.run = ""

    def take_imu(self, stamp: float, turn: np.ndarray, push: np.ndarray) -> None:
        with self.guard:
            self.path.add_inertial(stamp, turn, push)

    def take_tracks(self, stamp: float, speed: float) -> None:
        with self.guard:
            self.path.add_tracks(stamp, speed)
        self.new_image.set()

    def take_image(self, stamp: float, get) -> None:
        """get: a function that gives the full image, so that images that are not needed cost nothing."""
        with self.guard:
            if stamp > self.image_time:
                self.image_at, self.image_time = time.monotonic(), stamp
                self.images.append((stamp + self.s.sensors.image_after_imu, get))
        self.new_image.set()

    def take_plan(self, run: str, row: list[float], way: float) -> None:
        """The way that the planner has chosen, at this driven distance."""
        if run == self.run:
            self.plan = Plan(*row), float(way)

    # ------------------------------------------------------------------------------------------------- state

    def state(self) -> tuple[bool, str]:
        """Is everything fine, and if not, why? The guard lets nothing pass if this says no."""
        fine, text = self.net.state(self.e.longest_computing)
        if not fine:
            return False, text
        if self.fault:
            return False, self.fault
        if not self.run:
            return False, "no drive is open"
        with self.guard:
            path, now = self.path, time.monotonic()
            if now - self.image_at > self.e.image_silent:
                return False, "no images from the camera"
            if not path.moving and (path.standing_for() < self.e.stand or not path.quiet()):
                return False, f"stand still, {min(path.standing_for(), self.e.stand):.0f} of {self.e.stand:.0f} s"
            if path.moving and not path.stood:
                return False, "the robot did not stand still at the start, open the drive again"
            if not self.answers:
                return False, "waits for the first ground"
            behind = self.way - (self.newest.way if self.newest else 0.0)
            if path.moving and self.way > self.s.planner.run_up and behind > self.e.ground_way:
                return False, f"the newest ground is {behind:.1f} m old"
        return True, "ready" if not path.moving else "drives"

    @property
    def way(self) -> float:
        return self.path.way(math.inf)

    def pose(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Attitude and place on the own path now, and the driven way."""
        t = self.path.known_until
        return self.path.attitude(t), self.path.place(t), self.path.way(t)

    def on_course(self, attitude: np.ndarray, place: np.ndarray) -> tuple[np.ndarray, float]:
        """Metres ahead and to the left of the start, and the heading against the one at the start."""
        if self.start_yaw is None:
            if not self.path.moving:
                return np.zeros(2), 0.0
            first = self.path.attitudes[0]
            self.start_yaw = math.atan2(first[1, 0], first[0, 0])
        yaw = math.atan2(attitude[1, 0], attitude[0, 0]) - self.start_yaw
        c, s = math.cos(self.start_yaw), math.sin(self.start_yaw)
        return np.array([c * place[0] + s * place[1], -s * place[0] + c * place[1]]), (yaw + math.pi) % (2 * math.pi) - math.pi

    def bend(self) -> float:
        """Present curvature: turn rate over speed. While the robot hardly moves, the one of the plan."""
        speed = self.path.speed
        if speed > 0.15:
            return self.path.turn_rate / speed
        return self.plan[0].first if self.plan and self.path.moving else 0.0

    # ------------------------------------------------------------------------------------------------- the threads

    def watch(self, work) -> None:
        """Runs one kind of work until the end. A fault is written down and stops the robot through state()."""
        while not self.ended:
            try:
                work()
            except Exception:
                self.log(traceback.format_exc())
                self.fault = f"fault in the eye: {traceback.format_exc().strip().splitlines()[-1][:120]}"
                time.sleep(0.2)

    def image_work(self) -> None:
        self.new_image.wait(0.1)
        self.new_image.clear()
        while True:
            with self.guard:
                if not self.run or not self.images or self.images[0][0] > self.path.known_until:
                    return
                stamp, get = self.images.popleft()
                turn, moving = self.turn, self.path.moving
                if not moving:  # one image is enough while the robot stands, but it has to be a fresh one
                    if self.path.standing_for() < self.e.stand or not self.path.quiet():
                        continue
                    if self.kept_place is not None:
                        if stamp - self.first_time < FRESH or self.waits_for_first:
                            continue
                        self.again()
                        turn = self.turn
                way = self.path.way(stamp)
                cell = math.floor(way / self.e.image_distance)
                if cell <= self.kept_cell:
                    continue
                attitude, place = self.path.attitude(stamp), self.path.place(stamp)
                if self.kept_place is None:
                    self.first_time = stamp
                else:
                    self.distance += float(np.linalg.norm(place - self.kept_place))
                self.kept_cell, self.kept_place = cell, place
                is_key = self.distance - self.key_distance >= self.e.key_distance
            self.keep(turn, stamp, get, attitude, place, is_key)

    def keep(self, turn: int, stamp: float, get, attitude, place, is_key: bool) -> None:
        """One image per 0.05 m. Every one helps to find the direction of travel, one per 0.25 m goes to the network."""
        done: list[np.ndarray] = []

        def finished() -> np.ndarray:
            if not done:
                done.append(self.small(get()))
            return done[0]

        travel, more = self.travel, {}
        if travel is not None:
            number = travel.add(finished, attitude, place)
            if is_key:
                more = travel.key(number, finished())
        if not is_key:
            return
        image = finished()
        with self.guard:
            if turn != self.turn:
                return
            self.key_distance = self.distance
            self.keys.append(Key(self.key_count, stamp, attitude, place, self.path.way(stamp), image, more))
            self.key_count += 1
        self.new_key.set()

    def network_work(self) -> None:
        self.new_key.wait(0.1)
        self.new_key.clear()
        while self.net.loaded:
            with self.guard:
                if not self.keys:
                    return
                turn = self.turn
                if self.window:  # all key images enter the window, but only the newest one is worth the computing
                    jobs = list(self.keys)[-12:]
                    self.keys.clear()
                else:
                    while len(self.keys) > self.e.stream_waiting:  # the stream takes every key image, unless it is behind
                        self.keys.popleft()
                    jobs = [self.keys.popleft()]
                reset, self.reset_network = self.reset_network, False
            if reset:
                self.net.ask(reset=1)
            for key in jobs:
                answer = self.net.ask(**self.message(key), want=int(key is jobs[-1]))
            self.lay(turn, jobs[-1], answer)

    def message(self, key: Key) -> dict:
        m = dict(image=key.image, K=self.small.lens, camera=self.s.camera, attitude=key.attitude, place=key.place,
                 time=key.time, way=key.way)  # fmt: skip
        if key.more:
            more = dict(key.more)
            back, where, depth = more.pop("touched")
            m.update(more, touched_back=back, touched_where=where, touched_depth=depth)
        return m

    def lay(self, turn: int, key: Key, answer: dict) -> None:
        """The answer of the network becomes a part of the map."""
        begin, depth = time.perf_counter(), answer.get("depth")
        if turn != self.turn:
            return
        self.answers += 1
        self.waits_for_first = False
        self.seconds["network"] = float(answer.get("seconds", 0.0))
        self.memory = float(answer.get("memory", 0.0))
        if depth is None:  # only in the replay: the paper has kept every third or fifth image of the rivals
            return
        self.sinkage = float(answer["sinkage"])
        if key.number == 0:
            self.ground.maps = []  # an older first image, somebody may have walked through it
        self.ground.see(depth, self.small.lens, self.s.camera, key.attitude, key.place, key.way, self.sinkage)
        self.seconds["map"] = time.perf_counter() - begin
        self.newest = key
        self.new_ground.set()
        self.publish("depth", dict(time=key.time, depth=depth, number=key.number))

    def ways_work(self) -> None:
        """Judges the ways from the present place, at once when there is new ground, else five times a second."""
        fresh = self.new_ground.wait(1 / self.e.ways_rate)
        self.new_ground.clear()
        newest = self.newest
        if newest is None or not self.run or not self.state()[0]:
            return
        begin = time.perf_counter()
        with self.guard:
            run, turn = self.run, self.turn
            time_now, (attitude, place, way) = self.path.known_until, self.pose()
            course, heading = self.on_course(attitude, place)
            now, plan = self.bend(), self.plan
            plan = plan[0].after(way - plan[1], self.rules) if plan else None
        ground, corner, sinkage = self.ground.joined(place)
        ways = candidates(self.rules, plan)
        yaw = math.atan2(attitude[1, 0], attitude[0, 0])
        costs, lines = stand_costs(self.feet, ground, corner, place, yaw, now, ways, sinkage)
        by_ground, kind, weight = costs, "ground", 0.0
        if self.tread and self.n.get("cost") in ("risk", "both", "head"):
            costs, kind = self.by_head(lines, place, yaw), "head"
            if self.n["cost"] == "both":
                costs = with_limits(costs, by_ground)
            if self.n["cost"] == "risk":
                weight = float(self.n.get("weight", 4.0))
        if turn != self.turn:
            return
        self.seconds["ways"] = time.perf_counter() - begin
        self.publish("ways", dict(
            run=run, net=self.net.name, kind=kind, time=time_now, image_time=newest.time, image_number=newest.number,
            image_way=round(newest.way, 3), way=round(way, 4), ahead=round(float(course[0]), 4),
            left=round(float(course[1]), 4), heading=round(heading, 5), now=round(now, 5), ways=np.round(ways, 5),
            stays=plan is not None, weight=weight, costs=np.round(costs, 4), ground_costs=np.round(by_ground, 3) if kind == "head" else None,
            sinkage=round(sinkage, 4), seconds={k: round(v, 3) for k, v in dict(self.seconds).items()},
            seen=round(float(np.isfinite(ground).mean()), 3), place=np.round(place, 4), own_heading=round(yaw, 5),
        ))  # fmt: skip
        if fresh:
            self.publish("ground", dict(time=newest.time, map=ground, corner=corner, cell=self.rules.map.cell))

    def by_head(self, lines: np.ndarray, place: np.ndarray, yaw: float) -> np.ndarray:
        """Costs from the traversability output: twice the probability that the robot cannot stand at a place, so that 1
        is the limit as for the four values. Places that no image has seen are free. As in the simulation."""
        c, s, some = math.cos(yaw), math.sin(yaw), lines[:, :, 1::2]  # one place every 0.2 m, as in the paper
        x = c * some[0] - s * some[1] + place[0]
        y = s * some[0] + c * some[1] + place[1]
        odds = self.net.judge(x=x, y=y, turn=yaw + some[2])
        cost = np.where(np.isfinite(odds), 2 / (1 + np.exp(-np.clip(np.nan_to_num(odds), -30, 30))), 0.0)
        out = np.repeat(cost, 2, 1)  # a place in between takes the worse one of its neighbours
        out[:, 2::2] = np.maximum(cost[:, 1:], cost[:, :-1])
        return out[:, : lines.shape[2]]

    def end(self) -> None:
        self.ended = True
        self.net.end()
