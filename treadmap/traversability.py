"""The traversability head: which ways in front of it can the vehicle drive?

The head belongs to the network. It reads the newest depth map, the image and the patches of the image encoder, which
the trunk has computed anyway. It lays the ground into a level map, moves the footprint of the vehicle over it, and
gives for every place on a way the log odds that the vehicle cannot stand there. A place is blocked if

    the vehicle tilts by more than 20 degrees,
    a wheel meets a step higher than a third of its diameter, or
    something under the vehicle is higher than its clearance.

The size of the vehicle is an input. The head was trained with vehicles between 0.57 and 1.52 m length and with a
clearance between 0.11 and 0.28 m. It does not know larger ones.

Level axes: x ahead, y to the left, z up against gravity. The origin lies on the ground below the camera.
All lengths are in metres.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import minimum_filter
from torch import Tensor, nn

CELL = 0.2  # side of a cell of the level map
AHEAD, SIDE = (1.0, 11.0), 4.6  # the map covers this range ahead and this far to each side
MAP = (50, 46)  # cells ahead and to the side
FIRST, LAST = 2.0, 10.0  # part of a way that is judged, from the rear of the vehicle to its front
MAX_TILT = 20.0  # degrees
FAN = tuple(0.012 * k for k in range(-6, 7))  # curvatures of the 13 ways of the paper, 1/m, left is positive

IMAGE = (320, 512)  # rows and columns of the image
HALF = (160, 256)  # rows and columns of the depth map that the head reads
JUMP = 1.192  # neighbouring pixels whose depths differ by a larger factor lie on two things
BETWEEN = 8  # points that are laid between two pixels, one above the other
NEAR, FAR = 0.5, 16.0  # depth of the points that are used
EVERY, EARLIER, BACK = 3, 6, 9.1  # every third image, at most six earlier ones, not farther back than this
HEIGHTS = (0.0, 0.1, 0.2, 0.35, 0.55, 0.8)  # heights over the lowest ground around at which the image is read
ENOUGH = 0.75  # a place counts if the camera has seen this share of the footprint


@dataclass(frozen=True)
class VehicleSize:
    """Size of a vehicle."""

    length: float
    width: float
    wheelbase: float  # from axle to axle, for tracks the length that touches the ground
    track: float  # from the middle of the left wheels to the middle of the right ones
    wheel_width: float
    wheel_diameter: float  # for tracks the height of the step that they climb, times three
    clearance: float  # free height under the body

    @property
    def largest_step(self) -> float:
        return self.wheel_diameter / 3


WARTHOG = VehicleSize(1.52, 1.38, 0.915, 1.136, 0.25, 0.61, 0.254)
SCOUT = VehicleSize(0.93, 0.699, 0.498, 0.583, 0.116, 0.33, 0.135)
SCOUT_MINI = VehicleSize(0.612, 0.58, 0.451, 0.49, 0.09, 0.16, 0.115)


@dataclass(frozen=True, eq=False)
class Ways:
    """Places of the middle of the vehicle on some ways, in level axes. Any way can be given, not only arcs."""

    x: np.ndarray  # ways x places
    y: np.ndarray  # ways x places
    heading: np.ndarray  # ways x places, radians to the left
    distance: np.ndarray  # places, metres driven from the origin to each of them


@lru_cache(maxsize=32)
def arcs(vehicle: VehicleSize, curvatures: tuple[float, ...] = FAN, step: float = 0.2) -> Ways:
    """Arcs that start at the vehicle, with one place after every `step` metres. curvatures: 1/m, left is positive."""
    s = np.arange(FIRST + vehicle.length / 2, LAST - vehicle.length / 2 + 1e-6, step)
    places = []
    for k in curvatures:
        straight = abs(k) < 1e-9
        places.append((s if straight else np.sin(k * s) / k, 0 * s if straight else (1 - np.cos(k * s)) / k, k * s))
    return Ways(*(np.stack(part) for part in zip(*places)), s)


@dataclass
class Traversability:
    """What the head says about the ways of one vehicle. All tensors: ways x places."""

    log_odds: Tensor  # that the vehicle cannot stand at this place
    seen: Tensor  # share of the footprint that lies in the newest depth map
    front: np.ndarray  # places, metres from the camera to the front of the vehicle along the way

    @property
    def probability(self) -> Tensor:
        return torch.sigmoid(self.log_odds)

    @property
    def cost(self) -> Tensor:
        """Log odds of the worst place of every way that the camera has seen (ways). The best way has the lowest."""
        return self.log_odds.masked_fill(self.seen < ENOUGH, -math.inf).amax(-1)

    def free_distance(self, limit: float = 0.0) -> np.ndarray:
        """How far the front of the vehicle comes on every way before the first blocked place (ways), metres.

        limit: log odds from which a place counts as blocked.
        """
        blocked = ((self.log_odds > limit) & (self.seen >= ENOUGH)).cpu().numpy()
        return np.where(blocked.any(-1), self.front[blocked.argmax(-1)], LAST)


# ------------------------------------------------------------------------------------------------ level map


@dataclass
class Kept:
    """What the head keeps of an image."""

    log_depth: Tensor  # HALF
    light: Tensor  # brightness, red and blue against green, in units of the contrast (3, HALF)
    camera: np.ndarray  # from its axes to the fixed axes of the drive (4 x 4)
    driven: float  # way since the first image


@dataclass
class LevelMap:
    """The ground in front of the vehicle in square cells (MAP). nan where the newest depth map has no point."""

    middle: Tensor  # median height of the points
    high: Tensor  # 80th of 100
    low: Tensor  # 20th of 100
    filled: Tensor  # median without holes
    light: Tensor  # brightness, its spread, and two colours (4, MAP), 0 where nothing was seen


def look(image: Tensor) -> Tensor:
    """Brightness and two colours of an image of HALF size, in units of its contrast (3, HALF). image: bytes."""
    small = F.avg_pool2d(image[None].float(), 2)[0]
    small = torch.floor(small + 0.5)  # whole numbers, as they were in the training
    grey = small.mean(0)
    contrast = grey[80:].std(correction=0).clamp(min=8)
    return torch.stack([grey - grey[80:].mean(), small[0] - small[1], small[2] - small[1]]) / contrast


def cell_of(x: Tensor, y: Tensor) -> Tensor:
    """Number of the cell under a place, -1 outside of the map."""
    i, j = torch.floor((x - AHEAD[0]) / CELL).long(), torch.floor((y + SIDE) / CELL).long()
    inside = (i >= 0) & (i < MAP[0]) & (j >= 0) & (j < MAP[1])
    return torch.where(inside, i * MAP[1] + j, -1)


def lay_points(depth: Tensor, K: Tensor, to_level: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Points of some depth maps in level axes.

    depth: images, HALF. K: lens for HALF. to_level: images, 3, 4. Pixels on one surface are joined by points between
    them, so that also far ground is covered. A pixel between two things is left out.
    Returns for every point: image, pixel, cell and height.
    """
    rows, columns = HALF
    good = (depth > 0.05) & (depth < 1e4)

    def apart(a: Tensor, b: Tensor, valid: Tensor) -> Tensor:
        return valid & ((a > b * JUMP) | (b > a * JUMP))

    left, right, above, below = (torch.zeros_like(good) for _ in range(4))
    left[:, :, 1:] = apart(depth[:, :, 1:], depth[:, :, :-1], good[:, :, :-1])
    right[:, :, :-1] = apart(depth[:, :, :-1], depth[:, :, 1:], good[:, :, 1:])
    above[:, 1:] = apart(depth[:, 1:], depth[:, :-1], good[:, :-1])
    below[:, :-1] = apart(depth[:, :-1], depth[:, 1:], good[:, 1:])
    good = good & ~((left & right) | (above & below))
    joined = torch.zeros_like(good)
    joined[:, 1:] = good[:, 1:] & good[:, :-1] & ~above[:, 1:]

    part = torch.arange(BETWEEN, device=depth.device).float()[:, None, None, None] / BETWEEN
    upper = torch.cat([depth[:, :1], depth[:, :-1]], 1)
    z = 1 / ((1 - part) / depth.clamp(min=1e-3) + part / upper.clamp(min=1e-3))  # straight in the picture
    used = torch.where(part == 0, good, joined) & (z >= NEAR) & (z <= FAR)
    v, u = torch.meshgrid(
        torch.arange(rows, device=depth.device), torch.arange(columns, device=depth.device), indexing="ij"
    )
    right_, down = (u + 0.5 - K[0, 2]) / K[0, 0] * z, (v - part + 0.5 - K[1, 2]) / K[1, 1] * z
    place = [
        t[None, :, 0, None, None] * right_
        + t[None, :, 1, None, None] * down
        + t[None, :, 2, None, None] * z
        + t[None, :, 3, None, None]
        for t in to_level.unbind(1)
    ]
    cell = cell_of(place[0], place[1])
    chosen = (used & (cell >= 0)).nonzero(as_tuple=True)
    return chosen[1], chosen[2] * columns + chosen[3], cell[chosen], place[2][chosen]


def in_order(group: Tensor, height: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sorts points by group and height. Returns the order, the groups, and their first point and number of points."""
    order = height.argsort()
    order = order[group[order].argsort(stable=True)]
    groups, count = torch.unique_consecutive(group[order], return_counts=True)
    return order, groups, count.cumsum(0) - count, count


def fill(height: Tensor) -> Tensor:
    """Empty cells take the lowest of their known neighbours, ring by ring: hidden ground is ground.

    The map is small, so this is faster in the main memory than in many short steps on the card.
    """
    filled = height.cpu().numpy()
    filled = np.where(np.isfinite(filled), filled, np.inf)
    for _ in range(max(MAP)):
        empty = np.isinf(filled)
        if not empty.any():
            break
        filled = np.where(empty, minimum_filter(filled, 3, mode="constant", cval=np.inf), filled)
    return torch.from_numpy(np.where(np.isinf(filled), 0, filled).astype(np.float32)).to(height.device)


def draw_level_map(images: list[Kept], K: Tensor, newest_to_level: np.ndarray, camera_height: float) -> LevelMap:
    """The ground ahead from the newest image. Earlier images fill its holes and steady the light.

    images: the newest one last. K: lens for the full image. newest_to_level: from the axes of its camera to level
    axes (4 x 4). Things higher than the camera above the lowest ground around are left out.
    """
    device, cells, newest = images[-1].log_depth.device, MAP[0] * MAP[1], len(images) - 1
    to_level = np.stack([newest_to_level @ np.linalg.inv(images[-1].camera) @ q.camera for q in images])[:, :3]
    poses = torch.as_tensor(to_level, dtype=torch.float32, device=device)
    half = K * K.new_tensor([[0.5], [0.5], [1.0]])
    depth = torch.stack([q.log_depth for q in images]).clamp(-3, 5).exp()
    image, pixel, cell, height = lay_points(depth, half, poses)

    # the lowest ground around every cell
    order, groups, first, count = in_order(cell, height)
    lowest = height.new_full((cells,), math.inf)
    enough = count >= 2
    lowest[groups[enough]] = height[order][(first + (0.05 * (count - 1)).long())[enough]]
    lowest = -F.max_pool2d(-lowest.view(1, 1, *MAP), 7, 1, 3).flatten()
    chosen = height < lowest.clamp(max=1e9)[cell] + camera_height
    image, pixel, cell, height = image[chosen], pixel[chosen], cell[chosen], height[chosen]

    # heights of the newest image, and the median of the nearest image where it has none
    order, groups, first, count = in_order(cell * len(images) + image, height)
    height_in_order = height[order]

    def part(share: float) -> Tensor:
        return height_in_order[first + (share * (count - 1) + 0.5).long()]

    where, by = groups // len(images), groups % len(images)
    maps = height.new_full((3, cells), math.nan)
    of_newest = by == newest
    for row, share in zip(maps, (0.5, 0.8, 0.2)):
        row[where[of_newest]] = part(share)[of_newest]
    x, y = cell_middles(device)
    distance = torch.hypot(x.flatten()[where] - poses[by, 0, 3], y.flatten()[where] - poses[by, 1, 3])
    table = height.new_full((len(images), cells), math.inf)
    table[by, where] = distance
    medians = height.new_full((len(images), cells), math.nan)
    medians[by, where] = part(0.5)
    nearest = medians.gather(0, table.argmin(0)[None])[0]
    middle = torch.where(torch.isfinite(maps[0]), maps[0], nearest)

    # light: mean over all points of a cell
    colours = torch.stack([q.light for q in images]).flatten(2)[image, :, pixel].double()
    number = torch.bincount(cell, minlength=cells).clamp(min=1)
    total = lambda values: torch.bincount(cell, values, minlength=cells) / number  # noqa: E731
    bright = total(colours[:, 0])
    spread = (total(colours[:, 0] ** 2) - bright**2).clamp(min=0).sqrt()
    light = torch.stack([bright, spread, total(colours[:, 1]), total(colours[:, 2])]).float()
    middle_map, high, low = maps.view(3, *MAP)
    return LevelMap(middle_map, high, low, fill(middle.view(MAP)), light.view(4, *MAP))


def cell_middles(device: torch.device) -> tuple[Tensor, Tensor]:
    """x and y of the middle of every cell (MAP each)."""
    x = AHEAD[0] + CELL * (torch.arange(MAP[0], device=device) + 0.5)
    y = -SIDE + CELL * (torch.arange(MAP[1], device=device) + 0.5)
    return torch.meshgrid(x, y, indexing="ij")


# ------------------------------------------------------------------------------------------------ footprints


class Footprints:
    """Which cells of the map lie under the vehicle at every place of some ways. Cell MAP[0] * MAP[1] is outside."""

    def __init__(self, vehicle: VehicleSize, ways: Ways, device: torch.device):
        self.vehicle = vehicle
        self.cos, self.sin = np.cos(ways.heading)[..., None], np.sin(ways.heading)[..., None]
        self.x, self.y = np.asarray(ways.x, float)[..., None], np.asarray(ways.y, float)[..., None]
        v, tensor = vehicle, lambda a: torch.as_tensor(a, device=device)  # noqa: E731

        def spread(size: float) -> np.ndarray:
            """Places over the length or the width, half a cell inside, at most 0.1 m apart."""
            inside = size - CELL
            return np.linspace(-inside / 2, inside / 2, max(3, int(np.ceil(inside / 0.1)) + 1))

        body = np.stack(np.meshgrid(spread(v.length), spread(v.width), indexing="ij"), -1).reshape(-1, 2)
        across = np.array([-0.25, 0.25]) * v.wheel_width
        wheels = np.concatenate(  # front left, front right, rear left, rear right, four points each
            [
                np.stack(
                    np.meshgrid(
                        end * v.wheelbase / 2 + np.array([-0.05, 0.05]), side * v.track / 2 + across, indexing="ij"
                    ),
                    -1,
                ).reshape(-1, 2)
                for end in (1, -1)
                for side in (1, -1)
            ]
        )
        n = max(1, int(round(v.wheelbase / 2 / CELL)))
        along = np.arange(-n, n + 1) * CELL
        rails = np.concatenate(
            [np.stack([along, np.full(len(along), side * v.track / 2 + a)], -1) for side in (1, -1) for a in across]
        )
        shape = self.x.shape[:-1]
        self.body = tensor(self.nearest(body))
        self.rails = tensor(self.nearest(rails)).reshape(*shape, 2, 2, len(along))
        index, weight = self.around(wheels)
        self.wheels, self.weights = tensor(index).reshape(*shape, 4, 16), tensor(weight).reshape(*shape, 4, 16)
        self.offsets = tensor(body.astype(np.float32))

    def place(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points of the vehicle (n x 2) in level axes, ways x places x n each."""
        x = self.x + self.cos * points[:, 0] - self.sin * points[:, 1]
        return x, self.y + self.sin * points[:, 0] + self.cos * points[:, 1]

    @staticmethod
    def number(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        inside = (i >= 0) & (i < MAP[0]) & (j >= 0) & (j < MAP[1])
        return np.where(inside, i * MAP[1] + j, MAP[0] * MAP[1]).astype(np.int64)

    def nearest(self, points: np.ndarray) -> np.ndarray:
        x, y = self.place(points)
        return self.number(np.floor((x - AHEAD[0]) / CELL).astype(int), np.floor((y + SIDE) / CELL).astype(int))

    def around(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The four cells around every point, and their weights in the mean of the four points of a wheel."""
        x, y = self.place(points)
        a, b = (x - AHEAD[0]) / CELL - 0.5, (y + SIDE) / CELL - 0.5
        i, j = np.floor(a).astype(int), np.floor(b).astype(int)
        a, b = a - i, b - j
        index = np.stack([self.number(i + p, j + q) for p in (0, 1) for q in (0, 1)], -1)
        weight = np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], -1) / 4
        return index, weight.astype(np.float32)

    def seen(self, known: Tensor) -> Tensor:
        """Share of the footprint that lies on known cells (ways, places). known: MAP, bool."""
        return F.pad(known.flatten().float(), (0, 1))[self.body].mean(-1)

    def worst_values(self, height: Tensor) -> Tensor:
        """Roll, pitch, largest step and highest thing under the vehicle, each divided by its limit (.., places, 4).

        height: a map without holes (MAP).
        """
        v, height = self.vehicle, F.pad(height.flatten(), (0, 1))
        contact = (height[self.wheels] * self.weights).sum(-1)
        front_left, front_right, rear_left, rear_right = contact.unbind(-1)
        pitch = (front_left + front_right - rear_left - rear_right) / 2 / v.wheelbase
        roll = (front_left + rear_left - front_right - rear_right) / 2 / v.track
        rail = height[self.rails].mean(-2)
        step = (rail.diff(dim=-1) - pitch[..., None, None] * CELL).abs().amax((-1, -2))
        plane = (
            contact.mean(-1, keepdim=True)
            + pitch[..., None] * self.offsets[:, 0]
            + roll[..., None] * self.offsets[:, 1]
        )
        above = (height[self.body] - plane).amax(-1).clamp(min=0)
        tilt = [torch.rad2deg(torch.atan(slope.abs())) / MAX_TILT for slope in (roll, pitch)]
        return torch.stack([*tilt, step / v.largest_step, above / v.clearance], -1)


# ------------------------------------------------------------------------------------------------ network


class Residual(nn.Module):
    """Two convolutions that change the map a little."""

    def __init__(self, channels: int, groups: int, dilation: int):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.first = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.middle = nn.GroupNorm(groups, channels) if groups == 8 else nn.Identity()
        self.second = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.second(F.silu(self.middle(self.first(F.silu(self.norm(x))))))


class PictureLayers(nn.Module):
    """Small layers that look at the image and its depth map in the picture. At 9 m, a thing of 0.4 m is about nine
    pixels high in the picture but hardly to be seen in a map from above."""

    def __init__(self, channels: int = 24):
        super().__init__()
        self.inlet = nn.Sequential(nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1))
        self.join = nn.Conv2d(16 + 4, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[Residual(channels, 4, dilation) for dilation in (1, 2, 4)])

    def forward(self, light: Tensor, geometry: Tensor) -> Tensor:
        """Features of the picture (channels, HALF). light, geometry: see Scene."""
        return self.blocks(self.join(torch.cat([self.inlet(light[None]), geometry[None]], 1)))[0]


@dataclass
class Scene:
    """What the networks of the head read about an image. It is computed once for all of them."""

    ground: Tensor  # 17 maps of the ground, see ground_channels
    patches: Tensor  # features of the encoder under every cell, and whether the cell lies in the picture (.., MAP)
    light: Tensor  # brightness of the image, plain and against its surroundings (2, IMAGE)
    geometry: Tensor  # height and depth of every pixel, and the steps to its neighbours (4, HALF)
    places: Tensor  # where points at six heights over every cell lie in the picture (1, heights * rows, columns, 2)
    behind: Tensor  # how far the depth map lies behind these points (heights, MAP)
    inside: Tensor  # whether they lie in the picture (heights, MAP)
    height: Tensor  # the ground without holes (MAP)

    def columns(self, features: Tensor) -> Tensor:
        """What the picture shows at six heights over every cell (.., MAP). features: from PictureLayers."""
        read = F.grid_sample(features[None].float(), self.places, align_corners=False)[0]
        read = read.unflatten(1, (len(HEIGHTS), MAP[0])) * self.inside
        return torch.cat([read, self.behind[None], self.inside[None]]).flatten(0, 1)


def compress(values: Tensor) -> Tensor:
    """Logarithm of values divided by their limits, cut at both ends."""
    return torch.log(values + 0.03).clamp(-3.5, 2.5)


class HeadNetwork(nn.Module):
    """One of the three networks of the head."""

    def __init__(self, width: int = 64, directions: int = 64, picture: int = 24):
        super().__init__()
        self.ground_in = nn.Conv2d(17, width, 3, padding=1)
        self.patches_in = nn.Sequential(nn.Conv2d(directions + 1, 32, 1), nn.SiLU(), nn.Conv2d(32, width, 3, padding=1))
        self.picture = PictureLayers(picture)
        columns = len(HEIGHTS) * (picture + 2)
        self.picture_in = nn.Sequential(nn.Conv2d(columns, 64, 1), nn.SiLU(), nn.Conv2d(64, width, 3, padding=1))
        self.blocks = nn.Sequential(*[Residual(width, 8, dilation) for dilation in (1, 2, 4, 2, 1)])
        self.norm = nn.GroupNorm(8, width)
        self.repair = nn.Conv2d(width, 1, 1)
        self.judge = nn.Sequential(
            nn.Linear(4 * width + 10, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, scene: Scene, feet: Footprints, values: Tensor) -> Tensor:
        """Log odds that the vehicle cannot stand (ways, places).

        values: of the ground as the depth map shows it, from Footprints.worst_values. The network repairs the ground,
        takes the same values from the repaired ground, and joins both with what it sees under the vehicle.
        """
        x = self.ground_in(scene.ground[None]) + self.patches_in(scene.patches[None])
        x = x + self.picture_in(scene.columns(self.picture(scene.light, scene.geometry))[None])
        x = F.silu(self.norm(self.blocks(x)))[0]
        repaired = scene.height + feet.vehicle.clearance * self.repair(x[None])[0, 0].float()
        x = F.pad(x.flatten(1), (0, 1))
        body, wheels = x[:, feet.body], x[:, feet.wheels[..., ::4]].mean(-1)
        read = [body.amax(-1), body.mean(-1), wheels.amax(-1), wheels.mean(-1)]
        for v in (values, feet.worst_values(repaired)):
            read += [compress(v).movedim(-1, 0), compress(v.amax(-1))[None]]
        return self.judge(torch.cat([r.float() for r in read]).movedim(0, -1))[..., 0]


def padded(m: Tensor, n: int) -> Tensor:
    """A map (rows, columns) with n more cells on every side, which repeat its border (1, 1, rows, columns)."""
    return F.pad(m[None, None], (n, n, n, n), mode="replicate")


def project(height: Tensor, to_level: Tensor, K: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Where points over the middles of the cells lie in the picture. height: any number of maps (n, MAP).

    Returns their places (n, MAP, 2), right and down from -1 to 1, their depth, and whether they lie in the picture.
    """
    x, y = (v.expand_as(height) for v in cell_middles(height.device))
    points = torch.stack([x, y, height], -1) - to_level[:, 3]
    right, down, depth = (points @ to_level[:, :3]).unbind(-1)  # the inverse of a turn is its transpose
    safe = depth.clamp(min=0.1)
    u = (K[0, 0] * right + K[0, 2] * depth) / safe / (IMAGE[1] / 2) - 1
    v = (K[1, 1] * down + K[1, 2] * depth) / safe / (IMAGE[0] / 2) - 1
    return torch.stack([u, v], -1), safe, (u.abs() < 1) & (v.abs() < 1) & (depth > 0.1)


def ground_channels(level: LevelMap, vehicle: VehicleSize) -> Tensor:
    """The 17 maps that the networks read (17, MAP). Heights are divided by the clearance of the vehicle."""
    g, one = level.filled, torch.ones(MAP, device=level.filled.device)

    def slopes(m: Tensor) -> tuple[Tensor, Tensor]:
        m = padded(m, 1)[0, 0]
        return (m[2:, 1:-1] - m[:-2, 1:-1]) / (2 * CELL), (m[1:-1, 2:] - m[1:-1, :-2]) / (2 * CELL)

    def in_clearances(m: Tensor) -> Tensor:
        return (torch.nan_to_num(m) / vehicle.clearance).clamp(-6, 6)

    smooth = F.avg_pool2d(padded(g, 4), 9, 1)[0, 0]
    lowest = -F.max_pool2d(padded(-g, 3), 7, 1)[0, 0]
    x, y = cell_middles(g.device)
    light = level.light.clamp(-4, 4)
    channels = [in_clearances(g - smooth), in_clearances(g - lowest)]
    channels += [in_clearances(level.high - level.middle), in_clearances(level.low - level.middle)]
    channels += [s.clamp(-3, 3) for s in slopes(g)] + [4 * s.clamp(-1, 1) for s in slopes(smooth)]
    channels += [torch.isfinite(level.middle).float(), light[0] / 2, light[1], light[2], light[3], x / 10, y.abs() / 5]
    channels += [one * math.log(vehicle.clearance / 0.2), one * math.log(vehicle.largest_step / 0.1)]
    return torch.stack(channels)


def light_of(image: Tensor) -> Tensor:
    """Brightness in units of the contrast, plain and against its surroundings (2, IMAGE). image: bytes (3, IMAGE)."""
    red, green, blue = image.long().unbind(0)
    grey = ((red * 4899 + green * 9617 + blue * 1868 + 8192) >> 14).float()
    lower = grey[120:]
    grey = (grey - lower.mean()) / lower.std().clamp(min=8)
    around = F.avg_pool2d(padded(grey, 8), 17, 1)[0, 0]
    return torch.stack([grey, grey - around]).clamp(-4, 4)


def geometry_of(log_depth: Tensor, to_level: Tensor, K: Tensor) -> Tensor:
    """Height and depth of every pixel, and the steps to its neighbours (4, HALF). K: lens for IMAGE."""
    rows, columns = (torch.arange(n, device=K.device) * 2 + 1.0 for n in HALF)
    v, u = torch.meshgrid(rows, columns, indexing="ij")
    rays = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)])
    height = torch.einsum("a,avu->vu", to_level[2, :3], rays) * log_depth.clamp(max=3.5).exp() + to_level[2, 3]
    across = F.pad(log_depth[:, 1:] - log_depth[:, :-1], (0, 1)).clamp(-0.3, 0.3) * 5
    down = F.pad(log_depth[1:] - log_depth[:-1], (0, 0, 0, 1)).clamp(-0.3, 0.3) * 5
    return torch.stack([height.clamp(-1.5, 2.5) * 2, (log_depth - 2).clamp(-3, 2), across, down])


def read_scene(
    image: Tensor,
    log_depth: Tensor,
    patches: Tensor,
    K: Tensor,
    to_level: Tensor,
    level: LevelMap,
    vehicle: VehicleSize,
) -> Scene:
    """Brings the image, its depth map and the features of the encoder to the cells of the level map.

    image: bytes (3, IMAGE). log_depth: HALF. patches: features of the encoder (n, rows, columns). K: lens for IMAGE.
    """
    at, _, seen = project(level.filled[None], to_level, K)
    under = F.grid_sample(patches[None], at, align_corners=False)[0]
    lowest = F.avg_pool2d(F.pad(-F.max_pool2d(padded(-level.filled, 3), 7, 1), (1, 1, 1, 1), mode="replicate"), 3, 1)
    at, depth, inside = project(torch.stack([lowest[0, 0] + h for h in HEIGHTS]), to_level, K)
    at = at.flatten(0, 1)[None]
    drawn = F.grid_sample(log_depth[None, None], at, mode="nearest", padding_mode="border", align_corners=False)
    behind = (drawn.view_as(depth) - depth.log()).clamp(-0.5, 0.5) * 4
    return Scene(
        ground=ground_channels(level, vehicle),
        patches=torch.cat([under * seen, seen.float()]),
        light=light_of(image),
        geometry=geometry_of(log_depth, to_level, K),
        places=at,
        behind=behind * inside,
        inside=inside.float(),
        height=level.filled,
    )


class TraversabilityHead(nn.Module):
    """The complete head: three small networks that were trained one after the other, their log odds are averaged."""

    def __init__(self, networks: int = 3, width: int = 1024, directions: int = 64):
        super().__init__()
        self.networks = nn.ModuleList(HeadNetwork(directions=directions) for _ in range(networks))
        self.register_buffer("patch_mean", torch.zeros(width))  # of the patches of the encoder
        self.register_buffer("patch_directions", torch.zeros(width, directions))  # their main directions, scaled
        self.reset()

    def reset(self) -> None:
        """Forgets the drive."""
        self.kept: deque[Kept] = deque(maxlen=EVERY * EARLIER + 1)
        self.last: tuple[VehicleSize, Ways, Footprints] | None = None

    def footprints(self, vehicle: VehicleSize, ways: Ways, device: torch.device) -> Footprints:
        """The footprints of the last image serve again if the vehicle and its ways are the same."""
        if self.last is None or self.last[0] != vehicle or self.last[1] is not ways:
            self.last = vehicle, ways, Footprints(vehicle, ways, device)
        return self.last[2]

    def keep(self, image: Tensor, depth: Tensor, camera: np.ndarray) -> None:
        """Takes in the newest image. image: bytes (3, IMAGE). depth: metres (IMAGE). camera: see Kept."""
        log_depth = F.avg_pool2d(depth.clamp(min=1e-3).log()[None, None], 2)[0, 0]
        last = self.kept[-1] if self.kept else None
        driven = last.driven + float(np.linalg.norm(camera[:3, 3] - last.camera[:3, 3])) if last else 0.0
        self.kept.append(Kept(log_depth, look(image), camera, driven))

    def past(self) -> list[Kept]:
        """Every third image of the last nine metres, the newest one last."""
        chosen = list(self.kept)[::-1][::EVERY][: EARLIER + 1]
        return [q for q in chosen if chosen[0].driven - q.driven < BACK][::-1]

    @torch.no_grad()
    def forward(
        self,
        image: Tensor,
        patches: Tensor,
        K: Tensor,
        to_level: np.ndarray,
        height: float,
        vehicle: VehicleSize,
        ways: Ways,
    ) -> Traversability:
        """Judges the ways of a vehicle from the images that keep() has taken in.

        image: the newest one, bytes (3, IMAGE). patches: tokens of the encoder for it (rows, columns, width).
        K: lens. to_level: from contact.level_axes(). height: of the camera above the ground.
        """
        device = K.device
        level = draw_level_map(self.past(), K, to_level, height)
        turn = torch.as_tensor(to_level[:3], dtype=torch.float32, device=device)
        features = ((patches.float() - self.patch_mean) @ self.patch_directions).clamp(-8, 8).permute(2, 0, 1)
        scene = read_scene(image, self.kept[-1].log_depth, features, K, turn, level, vehicle)
        feet = self.footprints(vehicle, ways, device)
        values = feet.worst_values(level.filled)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            odds = [network(scene, feet, values).float() for network in self.networks]
        seen = feet.seen(torch.isfinite(level.middle))
        return Traversability(torch.stack(odds).mean(0), seen, ways.distance + vehicle.length / 2)
