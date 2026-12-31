"""The planner of the simulation, with the size and the limits of this robot. It is the same for all networks.

1. Ways. 13 arcs. Every arc begins with the present curvature of the vehicle and can go on after half of its length as
   it is or with one of five other curvatures. What is left of the last plan stays a candidate with a small bonus.
2. Stands. On every way the vehicle stands every few centimetres. Four values at every stand: roll, pitch, largest step
   along the tracks, and the highest thing in the foot print over the plane of the tracks. The last one counts from the
   ground on which the tracks will stand: the foretold sinkage is added for things that stand out.
3. Price. A stand is blocked if one value is over its limit. Free way: its worst value over its limit, and the
   direction to the goal. Blocked way: how many stands are blocked and by how much, near ones count more.
4. Price of TreadMap. Its traversability output gives a probability for every stand, so the risk of a way is weighed
   against the detour: -4 log(1 - p) with the largest probability p on the way, and the direction to the goal.

The first part (Ways, Feet, stand_costs) runs in the eye, where the ground is. The second part (choose) runs in the
planner node, which knows the goal and the corridor. With the numbers of WARTHOG, both together give the same choices
as the planner that was frozen for the simulation (test/test_planner.py).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .ground import MapSize, filled, stands_out
from .settings import Settings


@dataclass(frozen=True)
class Body:
    """Size and limits of a vehicle, in the axes of the vehicle."""

    front: float  # foremost and last part
    rear: float
    half_width: float
    front_contact: float  # middle of the front and of the rear contact with the ground
    rear_contact: float
    half_track: float
    track_width: float
    contact_spread: float  # the height of a contact is read so far before and behind its middle
    tilt: float  # degrees
    step: float
    clearance: float


@dataclass(frozen=True)
class Rules:
    """Ways and prices."""

    map: MapSize
    bend: float  # step between the curvatures of the 13 arcs, 1/m
    second: tuple[float, ...]  # curvatures of the second part
    reach: float  # length of a way
    split: float  # length of its first part
    stand: float  # distance between two stands
    lag: float  # metres in which the vehicle takes up a curvature
    near_goal: float  # way past the goal that costs as much as 30 degrees
    corridor_side: float  # the middle of the vehicle stays so far inside the corridor
    margin: float = 0.10  # room added on every side of the foot print
    sharp: float = 0.05  # things that stand out by more count with the foretold sinkage
    largest_turn: float = np.radians(60.0)
    goal: float = 0.6  # prices, all as in the simulation
    bending: float = 0.02
    stay: float = 0.3
    wall: float = 3.0
    many: float = 6.0
    near: float = 1.25
    base: float = 0.3
    cap: float = 1.0

    @property
    def fan(self) -> np.ndarray:
        """First and second curvature of all ways without the last plan (78 x 2)."""
        return np.array([(k, k2) for k in np.arange(-6, 7) * self.bend for k2 in (k, *self.second)])


INCH = 0.0254
WARTHOG = Body(  # the vehicle of the simulation, only for the comparison with its planner
    front=20 * INCH + 0.02 + 20 * INCH, rear=-21.25 * INCH - 0.02 - 21.25 * INCH, half_width=0.55 + 6.25 * INCH,
    front_contact=20 * INCH + 0.02, rear_contact=-21.25 * INCH - 0.02, half_track=0.55, track_width=0.305,
    contact_spread=0.2, tilt=20.0, step=0.61 / 3, clearance=0.254 + (1.190 - 1.097),
)  # fmt: skip
WARTHOG_RULES = Rules(
    map=MapSize(cell=0.2, cells=130, box=(1.0, 11.0, -4.6, 4.6), tall=0.976, back=4.0),
    bend=0.04, second=(-0.16, -0.08, 0.0, 0.08, 0.16), reach=9.6, split=4.8, stand=0.2, lag=0.4, near_goal=1.5,
    corridor_side=0.35,
)  # fmt: skip


def bunker(settings: Settings) -> tuple[Body, Rules]:
    """This robot. It has half the size of the vehicle of the simulation, so its ways are half as long and twice as
    curved, and the cells of its map are half as large. The prices stay as they were. Checked with the true ground of
    made-up courses only, never with a network: it arrives in 52 of 60, with cells of 0.2 m in 44 of 60."""
    v = settings.vehicle
    end = v.contact_length / 2
    body = Body(front=v.front, rear=-v.rear, half_width=v.half_width, front_contact=end, rear_contact=-end,
                half_track=v.half_track, track_width=v.track_width, contact_spread=0.05, tilt=v.tilt, step=v.step,
                clearance=v.clearance)  # fmt: skip
    size = MapSize(cell=0.1, cells=160, box=(0.6, 7.0, -3.4, 3.4), tall=float(settings.camera[2, 3]), back=4.0)
    rules = Rules(map=size, bend=0.08, second=(-0.32, -0.16, 0.0, 0.16, 0.32), reach=4.8, split=2.4, stand=0.1,
                  lag=0.2, near_goal=0.75, corridor_side=settings.planner.corridor_side)  # fmt: skip
    return body, rules


# ------------------------------------------------------------------------------------------------------- the ways


@dataclass
class Plan:
    """The chosen way: first curvature, metres that are left of its first part, second curvature."""

    first: float
    left: float
    second: float

    def after(self, driven: float, rules: Rules) -> Plan:
        """What is left of it after some more metres."""
        left = self.left - driven
        return Plan(self.first, left, self.second) if left > 0 else Plan(self.second, rules.split, self.second)

    @property
    def row(self) -> list[float]:
        return [self.first, self.left, self.second]


def candidates(rules: Rules, plan: Plan | None) -> np.ndarray:
    """All ways as first curvature, metres of the first part, second curvature. The last row is the last plan."""
    fan = rules.fan
    ways = np.c_[fan[:, 0], np.full(len(fan), rules.split), fan[:, 1]]
    return ways if plan is None else np.r_[ways, [plan.row]]


def follow(now: float, ways: np.ndarray, rules: Rules) -> np.ndarray:
    """x, y and turn of the vehicle at every stand of every way (3 x ways x stands), in level axes of the vehicle.

    now: present curvature. The vehicle takes up a new one within `lag` metres.
    """
    k1, split, k2 = ways.T
    h, n = rules.stand / 4, int(round(rules.reach / (rules.stand / 4)))
    k = np.full(len(ways), float(np.clip(now, -7.5 * rules.bend, 7.5 * rules.bend)))
    turn, x, y, out = np.zeros(len(ways)), np.zeros(len(ways)), np.zeros(len(ways)), np.zeros((3, len(ways), n))
    keep = 1 - np.exp(-h / rules.lag)
    for i in range(n):
        want = np.where((i + 0.5) * h < split, k1, k2)
        k = k + (want - k) * keep
        middle = turn + 0.5 * h * k
        x, y, turn = x + h * np.cos(middle), y + h * np.sin(middle), turn + h * k
        out[:, :, i] = x, y, turn
    return out[:, :, np.round(np.arange(rules.stand, rules.reach + 1e-6, rules.stand) / h).astype(int) - 1]


# ----------------------------------------------------------------------------------------------------- the stands


class Feet:
    """Places of the foot print in vehicle axes: four contacts, the whole foot print, two lines along each track."""

    def __init__(self, body: Body, rules: Rules):
        self.body, self.rules, self.cell = body, rules, rules.map.cell
        self.base, self.half = body.front_contact - body.rear_contact, body.half_track
        length = body.front - body.rear + 2 * rules.margin
        width = 2 * body.half_width + 2 * rules.margin
        middle, across = (body.front + body.rear) / 2, np.array([-0.25, 0.25]) * body.track_width
        self.middle = (body.front_contact + body.rear_contact) / 2

        def grid(x, y) -> np.ndarray:
            return np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)

        def spread(size: float, centre: float) -> np.ndarray:
            inside = size - self.cell  # half a cell inside on both sides
            return np.linspace(centre - inside / 2, centre + inside / 2, int(np.ceil(inside / 0.1)) + 1)

        self.contacts = np.concatenate(
            [
                grid(end + np.array([-1, 1]) * body.contact_spread, side * self.half + across)
                for end in (body.front_contact, body.rear_contact)
                for side in (1, -1)
            ]
        )
        self.all = grid(spread(length, middle), spread(width, 0.0))
        n = max(1, int(round(self.base / 2 / self.cell)))
        along = np.arange(-n, n + 1) * self.cell
        self.rails = np.concatenate(
            [np.stack([along, np.full(len(along), side * self.half + a)], -1) for side in (1, -1) for a in across]
        )
        self.rail_length = len(along)
        self.limits = np.array([body.tilt, body.tilt, body.step, body.clearance])

    def values(self, lines, ground, corner, foot, heading: float, sinkage: float, hard) -> np.ndarray:
        """Roll and pitch (degrees), step and highest thing over the plane of the tracks (m): ways x stands x 4.

        lines: from follow(). ground: map without holes. foot, heading: of the vehicle on the axes of the map.
        hard: cells that stand out, for them the foretold sinkage counts.
        """
        n, x, y = ground.shape[0], *(v[..., None].astype(np.float32) for v in lines[:2])
        cos, sin = np.cos(lines[2])[..., None].astype(np.float32), np.sin(lines[2])[..., None].astype(np.float32)
        turn = np.array([[np.cos(heading), np.sin(heading)], [-np.sin(heading), np.cos(heading)]], np.float32)
        shift, flat = (np.asarray(foot[:2]) - corner).astype(np.float32), ground.ravel()

        def at(places: np.ndarray) -> np.ndarray:
            """Places of the vehicle in cells of the map, ways x stands x places x 2."""
            p = places.astype(np.float32)
            here = np.stack([x + cos * p[:, 0] - sin * p[:, 1], y + sin * p[:, 0] + cos * p[:, 1]], -1)
            return (here @ turn + shift) / self.cell

        def cell(places: np.ndarray) -> np.ndarray:
            i = np.clip(at(places).astype(np.int32), 0, n - 1)
            return i[..., 0] * n + i[..., 1]

        a = at(self.contacts) - 0.5
        i = np.clip(np.floor(a).astype(np.int32), 0, n - 2)
        u, v, k = (a - i)[..., 0], (a - i)[..., 1], i[..., 0] * n + i[..., 1]
        z = flat[k] * (1 - u) * (1 - v) + flat[k + 1] * (1 - u) * v + flat[k + n] * u * (1 - v) + flat[k + n + 1] * u * v
        z = z.reshape(z.shape[:2] + (4, 4)).mean(-1)
        front_left, front_right, rear_left, rear_right = np.moveaxis(z, -1, 0)
        pitch = (front_left + front_right - rear_left - rear_right) / 2 / self.base
        roll = (front_left + rear_left - front_right - rear_right) / 2 / (2 * self.half)
        rail = flat[cell(self.rails)].reshape(z.shape[:2] + (2, 2, self.rail_length)).mean(-2)
        step = np.abs(np.diff(rail, axis=-1) - pitch[..., None, None] * self.cell).max((-1, -2))
        p, index = self.all.astype(np.float32), cell(self.all)
        plane = z.mean(-1)[..., None] + pitch[..., None] * (p[:, 0] - self.middle) + roll[..., None] * p[:, 1]
        above = (flat[index] - plane).max(-1)
        if sinkage > 0:
            above = np.maximum(above, (np.where(hard.ravel()[index], flat[index], -99.0) - plane).max(-1) + sinkage)
        return np.stack([np.degrees(np.arctan(np.abs(roll))), np.degrees(np.arctan(np.abs(pitch))), step, above], -1)


def stand_costs(feet: Feet, ground, corner, foot, heading: float, now: float, ways, sinkage: float):
    """Worst value over its limit at every stand of every way (ways x stands, blocked above 1), and the ways' lines."""
    lines = follow(now, ways, feet.rules)
    hard = stands_out(ground, feet.rules.sharp)
    values = feet.values(lines, filled(ground), corner, foot, heading, sinkage, hard)
    return (values / feet.limits).max(-1), lines


def with_limits(costs: np.ndarray, by_ground: np.ndarray) -> np.ndarray:
    """Costs of the traversability output, and the four limits have a veto: a stand that breaks one of them is blocked as
    well. Free ways keep the order of the output. An earlier form, not the one of the paper."""
    return np.where(by_ground > 1, np.maximum(costs, by_ground), costs)


# ------------------------------------------------------------------------------------------------------ the choice


@dataclass
class Task:
    """Where the vehicle has to go: metres ahead and left of the start."""

    goal: np.ndarray  # the point it heads for now
    half_width: float  # of the corridor
    route: np.ndarray | None = None  # start and all points (n x 2). None: the corridor lies around the line straight ahead
    last: bool = True  # the goal is the end of the route

    def aside(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distance of places from the middle of the corridor."""
        return np.abs(y) if self.route is None else beside_route(self.route, x, y)


def beside_route(route: np.ndarray, x, y) -> np.ndarray:
    """Distance of places from the lines that connect the points of a route."""
    out = np.full(np.shape(x), np.inf)
    for a, b in zip(route[:-1], route[1:]):
        way = b - a
        share = np.clip(((x - a[0]) * way[0] + (y - a[1]) * way[1]) / max(way @ way, 1e-9), 0, 1)
        out = np.minimum(out, np.hypot(x - a[0] - share * way[0], y - a[1] - share * way[1]))
    return out


@dataclass
class Choice:
    way: int  # number of the way
    bend: float  # curvature to drive now
    free: float  # metres to the first blocked stand, the reach if there is none
    worst: float  # largest cost on the way
    price: np.ndarray
    line: np.ndarray  # places of the way on the course, stands x 2
    blocked: int = 0  # number of ways with a blocked stand


def risk_price(costs: np.ndarray, along: np.ndarray, reach: float, weight: float) -> np.ndarray:
    """Price of the risk of every way. costs: twice the probability that a stand is blocked. A far stand counts up to half
    as much, because the way can still be changed before. This is TreadMap in the paper, with a weight of 4."""
    risk = (costs / 2 * (1 - 0.5 * along / reach)).max(1)
    return -weight * np.log(1 - 0.98 * risk)


def choose(rules: Rules, task: Task, costs, lines, ways, stays: bool, place, heading: float, risk: float = 0.0) -> Choice:
    """The cheapest way. costs, lines: from stand_costs(). stays: the last way is the last plan.

    place, heading: of the vehicle on the course (start at 0, 0, course along x).
    risk: 0 for the planner with limits. Above 0, it is the weight of the risk against the detour, and the costs are
    twice a probability.
    """
    r, reach = rules, rules.reach
    turn = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
    x, y = np.einsum("ij,j...->i...", turn, lines[:2]) + np.asarray(place)[:, None, None]
    along = np.arange(1, lines.shape[2] + 1) * r.stand
    far = float(np.hypot(*(task.goal - place)))
    turns = np.abs(lines[2]) <= r.largest_turn
    to_goal = np.logical_and.accumulate((along[None] <= max(min(reach, far), 5 * r.stand)) & turns, 1)
    to_goal[:, :5] = True
    use = to_goal
    if not task.last:  # behind a point in between the drive goes on, so the ground counts on the whole length of a way
        use = np.logical_and.accumulate(turns, 1)
        use[:, :5] = True
    cost = np.where(task.aside(x, y) > task.half_width - r.corridor_side, np.maximum(costs, 1.5), costs)
    cost = np.where(use, cost, 0.0)
    worst, bad = cost.max(1), cost > 1
    weight = r.near - along / reach
    many = (bad * (r.base + np.minimum(cost - 1, r.cap)) * weight).sum(1) / weight.sum()
    end = np.arange(len(ways)), to_goal.sum(1) - 1
    if far < reach:  # close to the goal: distance by which the way misses it
        off = np.minimum(np.hypot(task.goal[0] - x[end], task.goal[1] - y[end]) / r.near_goal, 4.0)
    else:  # direction to the goal at the end of the way, in 30 degrees
        off = np.arctan2(task.goal[1] - y[end], task.goal[0] - x[end]) - heading - lines[2][end]
        off = np.abs((off + np.pi) % (2 * np.pi) - np.pi) / np.radians(30)
    if risk > 0:
        price = risk_price(cost, along, reach, risk)
    else:
        price = np.where(bad.any(1), r.wall + r.many * many + 0.2 * np.minimum(worst, 5), worst)
    price = price + r.goal * off + r.bending * (np.abs(ways[:, 0]) + np.abs(ways[:, 2])) / 2 / (6 * r.bend)
    if stays:
        price[-1] -= r.stay
    k = int(np.argmin(price))
    free = float(along[np.argmax(bad[k])]) if bad[k].any() else reach
    return Choice(k, float(ways[k, 0]), free, float(worst[k]), price, np.stack([x[k], y[k]], 1), int(bad.any(1).sum()))


class Planner:
    """Both parts in one, for tests and for the replay without ROS."""

    def __init__(self, body: Body, rules: Rules, task: Task):
        self.feet, self.rules, self.task = Feet(body, rules), rules, task
        self.plan: Plan | None = None
        self.way = 0.0

    def decide(self, ground, corner, sinkage: float, foot, own_heading: float, way: float, place, heading, now=0.0):
        """ground, corner, sinkage: from GroundMap.joined(). foot, own_heading: on the own path. way: driven distance.
        place, heading: on the course. now: present curvature."""
        if self.plan is not None:
            self.plan = self.plan.after(way - self.way, self.rules)
        self.way = way
        ways = candidates(self.rules, self.plan)
        costs, lines = stand_costs(self.feet, ground, corner, foot, own_heading, now, ways, sinkage)
        choice = choose(self.rules, self.task, costs, lines, ways, self.plan is not None, place, heading)
        self.plan = Plan(*ways[choice.way])
        return choice, ways, costs


def with_values(rules: Rules, **changes) -> Rules:
    """Other numbers, only for trials."""
    size = {k: changes.pop(k) for k in list(changes) if k in ("cell", "cells", "box", "back", "tall")}
    return replace(rules, map=replace(rules.map, **size), **changes)
