"""Pictures that the trunk draws of a clip, and what the lidar says about them.

A picture is a map of the log depth in the unit of the trunk (treadmap/network.py). All functions keep the gradient
where the weights ask for one, unless they say otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from clips import Clip
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from treadmap.config import Config
from treadmap.drive import HEIGHT, WIDTH
from treadmap.local import LocalCorrection
from treadmap.network import TwoPartTrunk, join_window
from treadmap.rulers import Lens, PathRuler, StandingPlane, View
from treadmap.stream import Drawing, bend, read_rulers

NEAREST, FARTHEST = 1.1, 36.0  # depth of the lidar points that teach, in heights of the camera
GROUND_FARTHEST = 12.0  # points up to this depth can be ground, in heights
FEWEST_POINTS = 500  # images with fewer lidar points do not count
FEWEST_GROUND = 300  # with fewer points on the ground, all points of an image give its size
CELLS = (20, 32)  # rows and columns of cells with 16 x 16 pixels that share one depth of the standing plane


def clip_cameras(clip: Clip, unit: Tensor) -> Tensor:
    """From the axes of the first camera to those of every camera (images, 4, 4). unit: metres per unit of length."""
    cameras = torch.eye(4, device=clip.C.device).repeat(len(clip.C), 1, 1)
    cameras[:, :3, :3] = clip.R.transpose(1, 2) @ clip.R[0]
    cameras[:, :3, 3] = -torch.einsum("tab,ta->tb", clip.R, (clip.C - clip.C[0]) / unit)
    return cameras


def stream_unit(clip: Clip, config: Config) -> Tensor:
    """Metres per unit of the trunk, as in stream.PathMemory.cameras, but one value for the whole clip."""
    steps = (clip.C[1:] - clip.C[:-1]).norm(dim=-1)
    return (config.unit_steps * steps.median()).clamp(min=config.unit_min * clip.height)


@torch.no_grad()
def first_part(trunk: TwoPartTrunk, clip: Clip, cameras: Tensor) -> Tensor:
    """Tokens of all images after the first part (images, tokens, width). Every image only looks back."""
    patches, back = trunk.encode(clip.images), trunk.config.memory_images
    trunk.reset()
    tokens = [
        trunk.first_part(patches[t : t + 1], clip.lens, cameras[max(0, t - back) : t + 1]) for t in range(len(patches))
    ]
    trunk.reset()
    return torch.cat(tokens)


def joined_layers(
    trunk: TwoPartTrunk, tokens: Tensor, cameras: Tensor, which: range, bits: int
) -> tuple[Tensor, Tensor]:
    """Passes windows through layers in which all images of a window look at each other.

    tokens: windows, images, tokens, width. cameras: windows, images, 4, 4. bits: see network.Layers.pose_functions.
    Returns the tokens before the last of these layers and after it, both windows * images, tokens, width. For the
    gradient, every layer is computed a second time. This saves most of the memory.
    """
    join, poses = join_window(*tokens.shape[:2]), trunk.layers.pose_functions(cameras, bits)
    before = after = tokens.flatten(0, 1)
    for i in which:
        before, after = after, checkpoint(trunk.layers, after, [i], lambda layer: join, poses, use_reentrant=False)
    return before, after


def pictures_of(trunk: TwoPartTrunk, before: Tensor, after: Tensor) -> Tensor:
    """Log depth in the unit of the trunk (images, rows, columns) from the tokens of the last two layers."""
    parts = torch.cat([before, after], -1).split(4)  # some images at a time, only a matter of memory
    return torch.cat([checkpoint(trunk.pictures, part, use_reentrant=False) for part in parts])


def draw_windows(
    trunk: TwoPartTrunk, tokens: Tensor, cameras: Tensor, newest: list[int], images: int, all_images: bool = False
) -> Tensor:
    """Pictures of the images `newest`, each drawn from a window of its own (windows, rows, columns).

    tokens, cameras: of the whole clip, see first_part and clip_cameras. images: in a window. If the clip begins too
    late for a window, its first image is repeated. all_images: returns the pictures of all images of the windows
    (windows, images, rows, columns).
    """
    index = torch.tensor([[max(0, t - images + 1 + k) for k in range(images)] for t in newest], device=tokens.device)
    which = range(trunk.config.first_layers, trunk.config.all_layers)
    before, after = joined_layers(trunk, tokens[index], cameras[index], which, bits=32)
    if all_images:
        return pictures_of(trunk, before, after).unflatten(0, index.shape)
    last = slice(images - 1, None, images)
    return pictures_of(trunk, before[last], after[last])


def corrected(ruler: PathRuler, correction: LocalCorrection, view: View, picture: Tensor) -> Tensor:
    """A picture after the local correction, in the unit of the trunk. The path alone tells its size.

    The gradient of the local correction does not reach the picture that it has looked at.
    """
    plane = StandingPlane(view.lens, view.up, view.height, ruler.config)
    drawing = Drawing(picture.detach(), again={}, before=[], view=view, plane=plane)
    untouched = np.zeros(0, int), np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    with torch.no_grad():
        path = read_rulers(ruler, drawing, untouched, (0.0, 0.0))[1]
    return picture + bend(correction, drawing, path, float(path.size), share=1.0)


@dataclass
class Target:
    """What the lidar says about some images (images, rows, columns)."""

    log_depth: Tensor
    known: Tensor  # pixels with a lidar point at a useful distance
    ground: Tensor  # pixels with a point close to the standing plane
    weight: Tensor  # how much a pixel counts: ground three times, far points less

    @classmethod
    def of(cls, clip: Clip, config: Config) -> Target:
        """The target for all images of a clip."""
        depth, height = clip.depth, clip.height
        down = -(Lens(clip.lens, config.image_size).grid(*CELLS)[1] @ clip.up)
        plane = torch.where(down > 0.01, height / down.clamp(min=0.01), 60.0).clamp(0.3, 60.0)
        plane = plane.repeat_interleave(HEIGHT // CELLS[0], 0).repeat_interleave(WIDTH // CELLS[1], 1)
        known = (depth > NEAREST * height) & (depth < FARTHEST * height)
        ground = known & (depth < GROUND_FARTHEST * height) & ((1 - depth / plane).abs() < 0.75)
        if not (down > 0.01).any():  # a very narrow lens that only looks ahead
            ground = known & (depth < 9 * height)
        return cls(depth.clamp(min=0.1).log(), known, ground, known * (1 + 2 * ground) / (1 + depth / (8 * height)))

    def __getitem__(self, images: Tensor | list[int]) -> Target:
        return Target(*[value[images] for value in vars(self).values()])

    def enough(self) -> Tensor:
        """Images with enough points (images)."""
        return self.known.flatten(1).sum(1) > FEWEST_POINTS

    def sizes(self, off: Tensor) -> Tensor:
        """Best size of every picture: the middle over the ground (images). 0 for an image without enough points.

        off: log depth of the lidar minus log depth of the picture (images, rows, columns).
        """
        sizes, enough = off.new_zeros(len(off)), self.enough()
        for t in torch.nonzero(enough)[:, 0]:
            pixels = self.ground[t] if self.ground[t].sum() > FEWEST_GROUND else self.known[t]
            sizes[t] = off[t][pixels].median()
        return sizes


def enlarged(pictures: Tensor) -> Tensor:
    """Pictures (images, rows, columns) with the rows and columns of the images."""
    return F.interpolate(pictures[:, None], size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)[:, 0]
