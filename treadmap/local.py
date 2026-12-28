"""Local correction: the shape of a picture, checked along the driven path.

The size of the picture is right now, but single places may still be off. The picture is divided into fields of
8 x 8 pixels. Every field is tried at 17 sizes of its own and compared with the earlier images. A small network
over the grid of fields reads these curves and bends the picture.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import Config
from .rulers import ResidualBlock, View, pitch

IMAGES_AT_ONCE = 6  # earlier images that are compared in one go, only a matter of memory


class FieldNet(nn.Module):
    """Small network over the grid of fields, on three scales. It starts with zero."""

    def __init__(self, inputs: int, channels: int = 64):
        super().__init__()

        def pair() -> nn.Module:
            return nn.Sequential(ResidualBlock(channels, 1), ResidualBlock(channels, 2))

        self.inlet = nn.Conv2d(inputs, channels, 1)
        self.fine, self.middle, self.coarse = pair(), pair(), pair()
        self.to_middle = nn.Conv2d(channels, channels, 3, 2, 1)
        self.to_coarse = nn.Conv2d(channels, channels, 3, 2, 1)
        self.join_middle = nn.Conv2d(2 * channels, channels, 1)
        self.join_fine = nn.Conv2d(2 * channels, channels, 1)
        self.middle_out = ResidualBlock(channels, 1)
        self.fine_out = ResidualBlock(channels, 1)
        self.outlet = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.outlet.weight)
        nn.init.zeros_(self.outlet.bias)

    def forward(self, x: Tensor) -> Tensor:
        """One number for every field (images, rows, columns). x: images, inputs, rows, columns."""

        def with_larger(finer: Tensor, coarser: Tensor) -> Tensor:
            size = finer.shape[-2:]
            return torch.cat([finer, F.interpolate(coarser, size=size, mode="bilinear", align_corners=False)], 1)

        fine = self.fine(self.inlet(x))
        middle = self.middle(self.to_middle(fine))
        coarse = self.coarse(self.to_coarse(middle))
        middle = self.middle_out(self.join_middle(with_larger(middle, coarse)))
        fine = self.fine_out(self.join_fine(with_larger(fine, middle)))
        return self.outlet(fine)[:, 0]


class LocalCorrection(nn.Module):
    """Compares every field of a picture with the earlier images and returns a correction of the log depth."""

    def __init__(self, config: Config = Config()):
        super().__init__()
        self.config = config
        self.sizes = 2 * config.field_steps + 1
        steps = (torch.arange(self.sizes) - config.field_steps) * config.field_step
        self.register_buffer("steps", steps, persistent=False)
        self.net = FieldNet(4 * self.sizes + 5 + config.feature_channels)

    def compare(self, view: View, picture: Tensor, tilts: Tensor) -> tuple[Tensor, Tensor]:
        """Agreement of all places at the 17 sizes and how often they were seen.

        picture: log depth in metres on a grid with four places in every field (rows, columns). tilts: see forward.
        Returns two arrays (2, sizes, rows * columns), the first row for near images, the second for far ones.
        """
        size = picture.shape
        points = view.lens.grid(*size)[1].reshape(-1, 3) * torch.exp(picture).reshape(-1, 1)
        mine = F.normalize(F.interpolate(view.features[None], size=size, mode="area"), dim=1).flatten(2)
        same = picture.new_zeros(2, self.sizes, len(points))
        often, images = torch.zeros_like(same), picture.new_zeros(2, 1, 1)
        for some in torch.arange(len(view.earlier), device=picture.device).split(IMAGES_AT_ONCE):
            places, seen = view.lens.project(pitch(view.carry(points, self.steps, some), tilts[some][:, None, None]))
            there = F.grid_sample(view.earlier[some], places, mode="bilinear", align_corners=False)
            far = (view.steps[some] >= self.config.field_split).long()
            same.index_add_(0, far, (there * mine[:, :, None]).sum(1) * seen)
            often.index_add_(0, far, seen)
            images.index_add_(0, far, picture.new_ones(len(some), 1, 1))
        return same / often.clamp(min=1), often / images.clamp(min=1)

    def inputs(self, view: View, picture: Tensor, tilts: Tensor) -> Tensor:
        """Everything the small network sees of the fields (1, inputs, rows, columns). Arguments as in forward."""
        rows, columns = self.config.field_size
        finer = F.interpolate(picture[None, None], size=(2 * rows, 2 * columns), mode="area")
        same, often = self.compare(view, finer[0, 0], tilts)
        curves, often = [F.avg_pool2d(v.reshape(1, -1, 2 * rows, 2 * columns), 2) for v in (same, often)]
        curves = curves.reshape(2, self.sizes, rows, columns)
        curves = ((curves - curves.mean(1, keepdim=True)) * 8).reshape(1, -1, rows, columns)
        heights = F.avg_pool2d(finer, 2)[0, 0] - math.log(view.height)  # log distance in heights of the camera
        places, rays = view.lens.grid(rows, columns)
        drop = (-rays[..., 1] * torch.exp(heights)).clamp(-2, 2)
        images = torch.full_like(heights, len(view.earlier) / len(self.config.look_back))
        numbers = torch.stack([heights / 2 - 0.8, places[..., 1], places[..., 0], drop, images])
        context = F.interpolate(view.context[None], size=(rows, columns), mode="area") * 0.5
        return torch.cat([curves, often, numbers[None], context], 1)

    def forward(self, view: View, picture: Tensor, tilts: Tensor) -> Tensor:
        """Correction of the log depth for every field (rows, columns of the grid of fields).

        picture: log depth in metres (rows, columns). tilts: pitch of the camera against every earlier image in
        radians, from the path ruler.
        """
        return self.config.field_limit * torch.tanh(self.net(self.inputs(view, picture, tilts))[0])
