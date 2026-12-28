"""The rulers: what the vehicle knows about the size of a picture.

Path     The whole picture is tried at 25 sizes. For every size, the same places are looked up in earlier
         images, where the driven path says that they must have been seen. The right size makes them agree.
Plane    The wheels stand on the ground now, so the distance of the ground close to the vehicle is known.
Contact  Where a wheel has stood since, the distance in the earlier picture is known.

A picture is a map of the log depth in the unit of the trunk. Every reading is a size: the logarithm of the
metres per unit of the trunk. Places in a picture run from -1 to 1, to the right and down.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import Config

IMAGES_AT_ONCE = 8  # earlier images that are compared in one go, only a matter of memory


class Lens:
    """Projection of a camera without distortion."""

    def __init__(self, K: Tensor, image_size: tuple[int, int]):
        """K: lens matrix (3, 3) for an image with these rows and columns, in pixels."""
        rows, columns = image_size
        self.focal = torch.stack([2 * K[0, 0] / columns, 2 * K[1, 1] / rows])
        self.middle = torch.stack([2 * K[0, 2] / columns - 1, 2 * K[1, 2] / rows - 1])

    def grid(self, rows: int, columns: int) -> tuple[Tensor, Tensor]:
        """Middles of the cells of a grid over the picture (rows, columns, 2) and their points at a depth of one."""
        y = (torch.arange(rows, device=self.focal.device) + 0.5) / rows * 2 - 1
        x = (torch.arange(columns, device=self.focal.device) + 0.5) / columns * 2 - 1
        places = torch.stack([x[None].expand(rows, columns), y[:, None].expand(rows, columns)], -1)
        return places, torch.cat([(places - self.middle) / self.focal, torch.ones_like(places[..., :1])], -1)

    def project(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Places of points (..., 3) in the axes of the camera, and 1 where a point is seen, otherwise 0."""
        x, y, z = points.unbind(-1)
        depth = z.clamp(min=0.05)
        u = self.focal[0] * x / depth + self.middle[0]
        v = self.focal[1] * y / depth + self.middle[1]
        seen = (z > 0.3) & (u.abs() < 0.985) & (v.abs() < 0.985)  # 0.3 m ahead or more, and not on the border
        return torch.stack([u, v], -1), seen.float()


@dataclass
class View:
    """The new image and the earlier ones that it is compared with."""

    lens: Lens
    up: Tensor  # direction away from the ground in the axes of the camera (3)
    height: float  # camera above the ground under the wheels, metres
    features: Tensor  # features of the new image, length one (channels, rows, columns)
    context: Tensor  # what else the path ruler has seen in it, the same shape
    earlier: Tensor  # features of the earlier images (images, channels, rows, columns)
    turn: Tensor  # from the axes of the new camera to those of the earlier ones (images, 3, 3)
    way: Tensor  # place of the new camera in the axes of the earlier ones, metres (images, 3)
    steps: Tensor  # how far back the earlier images lie, in steps of Config.look_back (images)

    def carry(self, points: Tensor, sizes: Tensor, some: Tensor) -> Tensor:
        """Points (points, 3) at several sizes in the axes of some earlier cameras (images, sizes, points, 3)."""
        turned = points @ self.turn[some].transpose(1, 2)
        return turned[:, None] * torch.exp(sizes)[None, :, None, None] + self.way[some][:, None, None]


def pitch(points: Tensor, angle: Tensor) -> Tensor:
    """Points (..., 3) after the camera has pitched by the angle (radians, one axis less than the points)."""
    x, y, z = points.unbind(-1)
    cos, sin = torch.cos(angle), torch.sin(angle)
    down, ahead = y * cos - z * sin, y * sin + z * cos
    return torch.stack([x.expand_as(down), down, ahead], -1)


class ResidualBlock(nn.Module):
    """Two convolutions whose result is added to the input. It starts as the identity."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        nn.init.zeros_(self.layers[5].weight)
        nn.init.zeros_(self.layers[5].bias)

    def forward(self, x: Tensor) -> Tensor:
        """x: images, channels, rows, columns. The result has the same shape."""
        return x + self.layers(x)


class ImageFeatures(nn.Module):
    """Small network that turns an image into features for the comparison along the path."""

    def __init__(self, channels: int):
        super().__init__()
        self.inlet = nn.Conv2d(5, channels, 5, 2, 2)
        self.blocks = nn.Sequential(*[ResidualBlock(channels, dilation) for dilation in (1, 2, 4, 8, 2, 1)])
        self.outlet = nn.Conv2d(channels, channels, 1)

    @staticmethod
    def contrast(grey: Tensor, side: int) -> Tensor:
        """Brightness against the surroundings, a square with this side in pixels."""
        mean = F.avg_pool2d(grey, side, 1, side // 2, count_include_pad=False)
        square = F.avg_pool2d(grey * grey, side, 1, side // 2, count_include_pad=False)
        spread = torch.sqrt((square - mean * mean).clamp(min=0) + 1.5e-5)
        return ((grey - mean) / spread).clamp(-4, 4) * 0.5

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Features of length one and context, both images, channels, rows / 2, columns / 2.

        images: images, 3, rows, columns in 0..1.
        """
        mean, spread = images.mean((1, 2, 3), keepdim=True), images.std((1, 2, 3), keepdim=True)
        grey = images.mean(1, keepdim=True)
        x = [(images - mean) / spread.clamp(min=0.02), self.contrast(grey, 9), self.contrast(grey, 31)]
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            context = self.blocks(self.inlet(torch.cat(x, 1)))
            features = F.normalize(self.outlet(context), dim=1)
        return features.float(), context.float()


class PathReading(NamedTuple):
    """What the path ruler has read."""

    size: Tensor  # size on top of the size of the given picture, 0 if nothing was found
    log_error: Tensor  # log of its expected error, 0 if nothing was found
    found: bool  # whether there were enough earlier images and places
    tilts: Tensor  # pitch of the new camera against every earlier one that fits best, radians (images)


class SizeCurve(nn.Module):
    """Turns the agreement at all sizes and tilts into one size with its expected error."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        count, tilts = 2 * config.size_steps + 1, 2 * config.tilt_steps + 1
        steps = torch.arange(count) - config.size_steps
        self.register_buffer("sizes", torch.stack([steps * config.rough_step, steps * config.fine_step]), False)
        self.register_buffer("tilts", (torch.arange(tilts) - config.tilt_steps) * config.tilt_step, False)
        self.sharpness = nn.Parameter(torch.tensor(3.0))
        self.tilt_cost = nn.Parameter(torch.tensor(0.0))
        self.gain = nn.Parameter(torch.tensor(0.5))  # how much surer more images make: 0 like four, 1 independent
        self.join = nn.ModuleList([self.join_net(len(config.look_back) + 1) for _ in range(2)])
        self.error = nn.ModuleList([self.error_net(count) for _ in range(2)])

    @staticmethod
    def join_net(curves: int) -> nn.Module:
        """Joins the curves of all earlier images to one. It starts with zero."""
        net = nn.Sequential(
            nn.Conv1d(curves, 24, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 24, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 1, 5, padding=2),
        )
        nn.init.zeros_(net[4].weight)
        nn.init.zeros_(net[4].bias)
        return net

    @staticmethod
    def error_net(sizes: int) -> nn.Module:
        """Reads the log of the expected error out of the sorted curve. It starts with -3, an error of 5 %."""
        net = nn.Sequential(nn.Linear(sizes, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(net[2].weight)
        nn.init.constant_(net[2].bias, -3.0)
        return net

    def forward(self, agreement: Tensor, fine: int) -> Tensor:
        """Curve over the 25 sizes. Its softmax is the probability of every size.

        agreement: images, sizes, tilts. fine: 0 for the rough sizes, 1 for the fine ones.
        """
        images = len(agreement)
        # 0.25 makes softplus(tilt_cost) the cost of the largest tilt, which is two steps
        cost = F.softplus(self.tilt_cost) * (self.tilts / self.config.tilt_step) ** 2 * 0.25
        curves = torch.logsumexp(torch.exp(self.sharpness) * agreement - cost, 2)
        curves = curves - curves.mean(1, keepdim=True)
        curves = F.pad(curves, (0, 0, 0, len(self.config.look_back) - images))
        # The mean curve counts like four images. With more or fewer images, it counts more or less, as learned.
        total = curves.sum(0) / images * 4 * (images / 4.0) ** self.gain
        # The curves reach about 3 and the total about 12. The network gets and returns numbers of about one.
        return total + self.join[fine](torch.cat([curves, total[None] / 2])[None] / 4.0)[0, 0] * 4.0

    def peak(self, curve: Tensor, fine: int) -> tuple[Tensor, Tensor, Tensor]:
        """Size at the peak of the curve, log of its expected error, and index of the best of the 25 sizes."""
        sizes, chance = self.sizes[fine], torch.softmax(curve, 0)
        best = chance.argmax()
        near = (torch.arange(len(sizes), device=curve.device) - best).abs() <= self.config.peak_width
        size = (chance * near / (chance * near).sum() * sizes).sum()
        spread = (chance * (sizes - size) ** 2).sum().sqrt().clamp(min=0.004)  # at least a third of a fine step
        ordered = torch.sort(chance, descending=True)[0].clamp(min=1e-6).log().clamp(min=-12)
        learned = self.error[fine](ordered[None] / 6)[0, 0]  # the network gets numbers between -2 and 0
        # The width of the peak and the network count alike. The limits are errors of 0.7 and 100 %.
        return size, (torch.log(spread) * 0.5 + learned * 0.5).clamp(-5, 0), best


class PathRuler(nn.Module):
    """Finds the size of a picture along the driven path."""

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.features = ImageFeatures(config.feature_channels)
        self.weigh = nn.Linear(config.feature_channels + 3, 1)  # how much a place counts
        self.curve = SizeCurve(config)
        self.register_buffer("pattern", self.even_pattern(*config.feature_size), False)

    @staticmethod
    def even_pattern(rows: int, columns: int) -> Tensor:
        """Order of all places of a picture whose first n places are spread evenly, for any n."""
        y, x = torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij")
        order = (x * 0.7548776662466927 + y * 0.5698402909980532) % 1.0  # the two numbers of the R2 sequence
        return torch.argsort(order.reshape(-1), stable=True)

    def choose(self, view: View, picture: Tensor, count: int) -> tuple[Tensor, Tensor, Tensor, int]:
        """Places on the ground and on what stands on it.

        Returns their index in the picture (count), their points in metres (count, 3), their weight (count) and
        how many places there are at all. With fewer places than count, some come more than once.
        """
        c, h = self.config, view.height
        places, rays = view.lens.grid(*c.feature_size)
        depth, rays = torch.exp(picture).reshape(-1), rays.reshape(-1, 3)
        above = h + depth * (rays @ view.up)
        use = (depth > c.places_near * h) & (depth < c.places_far * h) & (above < c.places_high * h)
        found = self.pattern[use[self.pattern]]
        index = found[torch.arange(count, device=found.device) % len(found)] if len(found) else found
        log_depth, at = picture.reshape(-1)[index], places.reshape(-1, 2)[index]
        # minus one, so that the log depth lies around zero like the other numbers
        numbers = [view.context.flatten(1)[:, index].T, (log_depth - 1.0)[:, None], at[:, 1:], at[:, :1]]
        weights = F.softplus(self.weigh(torch.cat(numbers, 1))[:, 0])
        return index, rays[index] * torch.exp(log_depth)[:, None], weights, len(found)

    def agreement(self, view: View, index: Tensor, points: Tensor, weights: Tensor, fine: int) -> Tensor:
        """Mean agreement of the places with every earlier image (images, sizes, tilts)."""
        mine = view.features.flatten(1)[:, index]
        sizes, angles = self.curve.sizes[fine], torch.deg2rad(self.curve.tilts)[:, None]
        result = []
        for some in torch.arange(len(view.earlier), device=index.device).split(IMAGES_AT_ONCE):
            places, seen = view.lens.project(pitch(view.carry(points, sizes, some)[:, :, None], angles))
            there = F.grid_sample(view.earlier[some], places.flatten(1, 2), mode="bilinear", align_corners=False)
            same = (there * mine[None, :, None]).sum(1).reshape(seen.shape)
            counted = seen * weights
            mean = (same * counted).sum(-1) / counted.sum(-1).clamp(min=1e-4)
            # An image that sees less than 5 % of the places says nothing. Places that do not belong together agree by
            # about 0.1, so -0.2 is worse than all others.
            result.append(torch.where(seen.sum(-1) > 0.05 * len(index), mean, torch.full_like(mean, -0.2)))
        return torch.cat(result)

    def forward(self, view: View, picture: Tensor) -> PathReading:
        """Compares the picture in three rounds, first at rough sizes, then twice at fine sizes around the last answer.

        picture: log depth in metres at the first guess of the size, with the rows and columns of the features.
        """
        size = picture.new_zeros(())
        nothing = PathReading(size, size, False, picture.new_zeros(len(view.earlier)))
        if len(view.earlier) < 2:
            return nothing
        for fine, count in self.config.rounds:
            index, points, weights, places = self.choose(view, picture + size, count)
            if places == 0:
                return nothing
            agreement = self.agreement(view, index, points, weights, fine)
            step, log_error, best = self.curve.peak(self.curve(agreement, fine), fine)
            found = places >= self.config.places_min
            size = size + step * found
        # The best tilts are averaged. With 60, a tilt that agrees less by 0.05 counts a twentieth of the best one.
        tilts = torch.deg2rad((torch.softmax(60 * agreement[:, best], 1) * self.curve.tilts).sum(1))
        return PathReading(size, log_error * found, found, tilts)


class PlaneReading(NamedTuple):
    """What the standing plane says."""

    size: Tensor  # size on top of the size of the given picture, 0 if nothing was found
    log_spread: Tensor  # log of the scatter of the single patches, 0 if nothing was found
    found: Tensor  # whether enough patches lie close to the vehicle


class StandingPlane:
    """The plane through the wheel contacts, as every patch of the trunk would see it."""

    def __init__(self, lens: Lens, up: Tensor, height: float, config: Config):
        """up: direction away from the ground in the axes of the camera. height: camera above the plane, metres."""
        c = self.config = config
        down = -(lens.grid(*c.patches)[1] @ up)
        self.distance = torch.log(height / down.clamp(min=c.plane_down))  # log depth in metres
        met = (down > c.plane_down) & (self.distance < math.log(c.plane_limit * height))
        self.near = met & (self.distance < math.log(c.plane_near * height))
        ground = met & (self.distance < math.log(c.ground_far * height))
        self.ground = ground if ground.sum() >= c.ground_min else torch.ones_like(ground)
        far = torch.full_like(self.distance, math.log(c.horizon * height))
        self.guess = torch.where(down > 1 / c.horizon, self.distance, far)  # first guess of the picture

    def mean(self, patches: Tensor) -> Tensor:
        """Mean over the patches that lie on the ground."""
        return (patches * self.ground).sum() / self.ground.sum()

    def read(self, patches: Tensor) -> PlaneReading:
        """Size that brings the patches close to the vehicle onto the plane. patches: log depth in metres."""
        off = (self.distance - patches)[self.near]
        if len(off) < self.config.reading_min:
            zero = patches.new_zeros(())
            return PlaneReading(zero, zero, zero > 0)
        size = off.median()
        spread = torch.log((off - size).abs().median() + 0.01)
        limit = self.config.reading_limit
        return PlaneReading(size.clamp(-limit, limit), spread, torch.ones_like(size) > 0)


def read_contacts(touched: Sequence[np.ndarray], pictures: Sequence[Tensor], config: Config) -> tuple[Tensor, Tensor]:
    """How far the earlier pictures were off where a wheel has stood since.

    touched: images back (places), places in the picture of that image from -1 to 1 (places, 2), and log of the
        true distance in metres (places). See TreadMap.step.
    pictures: log depth in the unit of the trunk (rows, columns), the picture of the last image first.
    Returns, for 0 to 13 images back, the middle of the sizes that the places ask for (nan without a reading) and
    the number of places.
    """
    back, places, log_distance = touched
    size = np.full(config.touched_images + 1, np.nan, np.float32)
    count = np.zeros(config.touched_images + 1, np.float32)
    for j, picture in enumerate(pictures[: config.touched_images], start=1):
        index = np.flatnonzero(back == j)
        if len(index) < 2:
            continue
        at = torch.from_numpy(places[index]).to(picture)
        drawn = F.grid_sample(picture[None, None], at[None, None], mode="bilinear", align_corners=False)
        size[j] = np.median(log_distance[index] - drawn[0, 0, 0].cpu().numpy())
        count[j] = len(index)
    return torch.from_numpy(size), torch.from_numpy(count)
