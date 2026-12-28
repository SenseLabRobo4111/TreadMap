"""Memory of the size: carries the size of the scene from image to image and weighs the rulers.

The pictures of one window share one size. An earlier image has therefore been drawn twice, once in its own
window and once in the present one, and the difference of both pictures links the two windows. The wheels take
no part in this. The filter compares every ruler with the size that it expects from the links. A ruler that
suddenly disagrees gets a large noise, so wheels that slip do not pull the size away.

The path ruler reads a little too far, so a learned constant is taken off its reading. The gap between the two grounds
begins at 2 % and then follows the rulers. Nothing pulls it to a usual value.

All sizes are logarithms of metres per unit of the trunk. The first axis of all arrays are several drives at
once, which only the training uses.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import Config


def link(then: Tensor, now: Tensor, ground: Tensor, every: int) -> tuple[Tensor, Tensor]:
    """Middle and scatter of the difference between two pictures of the same image.

    then, now: log depth from its own window and from the present one (rows, columns). ground: patches of the
    present image that lie on the ground. every: only every n-th row and column is compared.
    """
    mask = F.interpolate(ground[None, None].float(), size=then.shape, mode="nearest")[0, 0] > 0
    off = (then[::every, ::every] - now[::every, ::every])[mask[::every, ::every]]
    middle = off.median()
    return middle, (off - middle).abs().median()


@dataclass
class Readings:
    """What the rulers say about one image. A log error or a log scatter is 0 where nothing was found."""

    level: Tensor  # size at which the picture lies on the standing plane on average (drives)
    path: Tensor  # size from the driven path, equal to level if nothing was found (drives)
    path_log_error: Tensor  # log of its expected error (drives)
    path_found: Tensor  # whether the path ruler has found something (drives)
    plane: Tensor  # size from the standing plane (drives)
    plane_log_spread: Tensor  # log of the scatter of the patches (drives)
    plane_found: Tensor  # whether enough patches lie close to the vehicle (drives)
    links: Tensor  # picture from its own window minus present one, for Config.links (drives, links), nan = none
    link_spread: Tensor  # scatter of this difference (drives, links)
    contact: Tensor  # size from the touched places by images back, 0 to 13 (drives, 14), nan = none
    contact_count: Tensor  # number of these places (drives, 14)
    turn: Tensor  # turn of the vehicle, 1 = 20 degrees per metre (drives)
    sharpness: Tensor  # log(1 + variance of the Laplacian of the image) / 6 - 1 (drives)

    def batch_of_one(self) -> Readings:
        """Readings without the axis of the drives -> the same for one drive, 32 bit numbers in the main memory."""
        return Readings(**{name: value.float().cpu()[None] for name, value in vars(self).items()})


class State(NamedTuple):
    """Size of the seen ground, gap down to the ground that carries, and their variances (drives)."""

    size: Tensor
    gap: Tensor
    size_var: Tensor
    joint_var: Tensor
    gap_var: Tensor

    def limited(self) -> State:
        """The state with variances that neither vanish nor run away when the rulers are silent for long."""
        return self._replace(size_var=self.size_var.clamp(1e-6, 0.1), gap_var=self.gap_var.clamp(1e-6, 0.05))

    def corrected(self, off: Tensor, with_gap: float, noise: Tensor, use: Tensor, soft: Tensor) -> State:
        """One step of a Kalman filter with a reading of size + with_gap * gap.

        off: reading minus state. noise: variance of the reading. It grows with the square of a surprising
        difference, soft says from where on. use: 0 leaves the state as it is.
        """
        size, gap, a, b, c = self
        expected = a + 2 * with_gap * b + with_gap * with_gap * c
        noise = noise * (1 + off.detach() ** 2 / (soft * (noise + expected)))
        on_size = (a + with_gap * b) / (expected + noise) * use
        on_gap = (b + with_gap * c) / (expected + noise) * use
        return State(
            size + on_size * off,
            gap + on_gap * off,
            a - on_size * (a + with_gap * b),
            b - on_size * (b + with_gap * c),
            c - on_gap * (b + with_gap * c),
        )


class Links(nn.Module):
    """Carries the state from earlier images to the new one."""

    def __init__(self, config: Config):
        super().__init__()
        self.back = config.links
        self.noise = nn.Parameter(torch.tensor([-4.2, -3.9, -3.7, -3.5, -3.3]))  # log noise of every link
        self.slope = nn.Parameter(torch.tensor(0.5))  # how it grows with the scatter of the link
        self.gap_noise = nn.Parameter(torch.tensor(-4.5))  # log change of the gap from image to image

    def forward(self, r: Readings, past: Sequence[State]) -> State:
        """What to expect of the new image before any ruler has spoken. past: states so far, the newest last."""
        zero = torch.zeros_like(r.path)
        start = State(torch.where(r.path_found > 0, r.path, r.level), zero + 0.02, zero + 0.03, zero, zero + 0.004)
        if not past:
            return start
        known = torch.isfinite(r.links) & (torch.tensor(self.back) <= len(past))
        old = State(*[torch.stack(v, 1) for v in zip(*[past[-min(j, len(past))] for j in self.back])])
        scatter = torch.nan_to_num(r.link_spread, nan=0.2)
        var = old.size_var + torch.exp(2 * (self.noise + self.slope * torch.log(scatter / 0.01 + 0.3)))
        weight = torch.where(known, 1 / var, torch.zeros_like(var))
        weight = weight / weight.sum(1, keepdim=True).clamp(min=1e-9)
        linked = State(
            (weight * old.size).sum(1) + (weight * torch.nan_to_num(r.links)).sum(1),
            (weight * old.gap).sum(1),
            (weight * var).sum(1),
            (weight * old.joint_var).sum(1),
            (weight * old.gap_var).sum(1) + torch.exp(2 * self.gap_noise),
        )
        return State(*[torch.where(known.any(1), new, first) for new, first in zip(linked, start)]).limited()


def weighted_middle(values: Tensor, weights: Tensor) -> Tensor:
    """Middle of the values (drives, n) if every value came as often as its weight says (drives)."""
    order = torch.argsort(torch.where(weights > 0, values, torch.full_like(values, 9.0)), 1)
    summed = torch.cumsum(weights.gather(1, order), 1)
    place = (summed < summed[:, -1:] / 2).sum(1, keepdim=True).clamp(max=values.shape[1] - 1)
    return values.gather(1, order.gather(1, place))[:, 0]


def by_touched_places(
    r: Readings, state: State, past: Sequence[State], config: Config
) -> tuple[Tensor, Tensor, Tensor]:
    """Reading of the touched places minus state, its scatter, and whether there are enough places (drives).

    A place in an image of the present window speaks about the present picture through the link. A place in an
    older image is compared with the state of that image.
    """
    zero = torch.zeros_like(state.size)
    if len(past) < 3:
        return zero, zero, zero > 0
    off = []
    for j in range(1, len(past) + 1):
        difference = r.contact[:, j] - past[-j].size - past[-j].gap
        if j in config.links:
            across = r.links[:, config.links.index(j)]
            present = r.contact[:, j] + torch.nan_to_num(across) - state.size - state.gap
            difference = torch.where(torch.isfinite(across), present, difference)
        off.append(difference)
    off = torch.stack(off, 1)
    count = torch.nan_to_num(r.contact_count)[:, 1 : off.shape[1] + 1] * torch.isfinite(off)
    off, enough = torch.nan_to_num(off), count.sum(1) >= config.touched_min
    middle = torch.where(enough, weighted_middle(off, count), zero)
    scatter = ((off - middle[:, None]).abs() * count).sum(1) / count.sum(1).clamp(min=1)
    return middle, torch.where(enough, scatter, zero), enough


class SizeFilter(nn.Module):
    """One filter with 42 weights. It remembers the states of the last 13 images."""

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.links = Links(config)
        self.noise = nn.Linear(10, 3)  # log noise of path, plane and touched places from ten numbers
        nn.init.zeros_(self.noise.weight)
        self.noise.bias.data = torch.tensor([-2.8, -2.5, -2.7])
        self.softness = nn.Parameter(torch.tensor(1.0))  # log of soft in State.corrected
        self.path_offset = nn.Parameter(torch.tensor(0.0))  # how much too far the path ruler reads, log of the size
        self.reset()

    def reset(self) -> None:
        """Forgets all images."""
        self.past: deque[State] = deque(maxlen=self.config.touched_images)

    @staticmethod
    def evidence(r: Readings, path: Tensor, plane: Tensor, touched: Tensor, scatter: Tensor, enough: Tensor) -> Tensor:
        """Ten numbers that tell how far the rulers can be trusted (drives, 10). path, plane, touched: reading
        minus state. scatter, enough: of the touched places."""

        def tenths(off: Tensor) -> Tensor:
            return (off * 10).clamp(-3, 3)

        numbers = [
            torch.nan_to_num(r.path_log_error) / 3 + 1,
            torch.nan_to_num(r.plane_log_spread) / 3 + 1,
            tenths(scatter),
            torch.log1p(torch.nan_to_num(r.contact_count).sum(1)) / 4 * enough,
            tenths(path).abs(),
            tenths(plane).abs(),
            tenths(touched).abs(),
            tenths(path - plane).abs(),
            r.turn.clamp(0, 1),
            r.sharpness.clamp(-1, 1),
        ]
        return torch.stack(numbers, 1) * 0.5

    def forward(self, r: Readings) -> Tensor:
        """Takes in one image. Returns size, size + gap, and the logs of their expected errors (drives, 4)."""
        r = replace(r, path=r.path - self.path_offset)
        first = state = self.links(r, self.past)
        there, near, none = r.path_found > 0, r.plane_found > 0, torch.zeros_like(r.path)
        path = torch.where(there, r.path - state.size, none)
        plane = torch.where(near, r.plane - state.size - state.gap, none)
        touched, scatter, enough = by_touched_places(r, state, self.past, self.config)
        numbers = self.evidence(r, path, plane, touched, scatter, enough)
        noise, soft = torch.exp(2 * self.noise(numbers).clamp(-4.5, 0.5)), torch.exp(self.softness)
        state = state.corrected(path, 0.0, noise[:, 0], there.float(), soft)
        for off, k, use in ((plane, 1, near), (touched, 2, enough)):
            off = off - (state.size - first.size) - (state.gap - first.gap)
            state = state.corrected(off, 1.0, noise[:, k], use.float(), soft)
        self.past.append(state.limited())
        size, gap, a, b, c = state
        errors = [0.5 * torch.log(var.clamp(min=1e-7)) for var in (a, a + 2 * b + c)]
        return torch.stack([size, size + gap, *errors], 1)


class SizeMemory(nn.Module):
    """Mean of several filters that were trained with different random numbers."""

    def __init__(self, config: Config = Config(), filters: int = 3):
        super().__init__()
        self.filters = nn.ModuleList([SizeFilter(config) for _ in range(filters)])

    def reset(self) -> None:
        """Forgets all images."""
        for one in self.filters:
            one.reset()

    def forward(self, readings: Readings) -> Tensor:
        """As SizeFilter.forward: size, size + gap, and the logs of their expected errors (drives, 4)."""
        return torch.stack([one(readings) for one in self.filters]).mean(0)
