#!/usr/bin/env python3
"""Trains the trunk and the local correction in three stages. README.md has the commands one after the other.

    python train/trunk.py window --drives drives/ --output weights/window.pt

window  The trunk sees all twelve images of a clip at once, as Pi3X was made for. The layers 19 to 36 and the heads for
        the depth and for the cameras learn off road. 60 % of what they learn is kept.
four    From here on, the trunk works as a stream. Every image passes the first part once, and this part stays as it
        is. Windows of four images train the second part and the head for the depth, and the local correction with them.
eight   The same with windows of eight images, as the method uses them.
looks   Trains nothing. It writes the looks of the training images, which decide the share of the trained weights.

The lidar is the teacher. The loss asks for the right shape of a picture, not for its size, because the rulers and the
memory find the size. One update uses one clip of twelve images.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clips import Changes, Clip, clip_stream, earlier_images, validation_clips
from common import Networks, Progress, add_arguments, find_drives, load_networks, number, save_weights, sixteen_bits
from pictures import (
    FEWEST_GROUND,
    Target,
    clip_cameras,
    corrected,
    draw_windows,
    enlarged,
    first_part,
    joined_layers,
    pictures_of,
    stream_unit,
)

from treadmap.config import Config
from treadmap.drive import HEIGHT, WIDTH, Drive
from treadmap.network import REGISTERS, TwoPartTrunk, pixel_rays
from treadmap.rulers import Lens


@dataclass(frozen=True)
class Stage:
    """Settings of one stage."""

    updates: int
    planned: int  # the learning rate falls as if there were so many updates
    rate: float  # highest learning rate of the trunk
    first_layer: int  # the layers from this one on are trained, counted from 0
    first_clip: int  # number of the first clip, so every stage gets other clips
    images: int = 12  # in a window
    windows: int = 1  # in a clip that train the trunk, always the last one and some others
    hold: float = 0.0  # weight of the loss that keeps the level of the pictures


STAGES = {
    "window": Stage(updates=3000, planned=4000, rate=6e-6, first_layer=18, first_clip=1_000_000),
    "four": Stage(1500, 4000, 6e-6, first_layer=21, first_clip=1_500_000, images=4, windows=4, hold=0.2),
    "eight": Stage(1000, 2500, 5e-6, first_layer=21, first_clip=71_500_000, images=8, windows=3, hold=0.3),
}
CHANGES = Changes(gaps=(0.30, 0.83), way=True, colours=True)
FAVOUR = {"walker_": 1.8, "jackal_": 1.5}  # drives that come more often, because there are few km with these vehicles

CORRECTION_RATE = 5e-5  # highest learning rate of the local correction
WARM_UP = 200  # updates over which the learning rates rise
CLIPS_PER_SEED = 7_000_000  # numbers of clips between two seeds
SHARE_KEPT = 0.6  # part of the change that is kept after the first stage

# While the trunk learns, the path ruler compares fewer places than on a drive: rough (0) or fine (1) sizes, places.
RULER_ROUNDS = ((0, 600), (1, 1500), (1, 1500))

STREAM_LEVEL = -3.12  # log of the metres per unit of a picture over the metres per unit of the path in a stream
WINDOW_LEVEL = -1.44  # log of the camera heights per unit of a picture in a window of twelve images
LOOKS_PER_DRIVE = 40  # images of every training drive whose looks are kept


# ------------------------------------------------------------------------------------------------ loss


def soft(off: Tensor) -> Tensor:
    """Absolute value that hardly grows beyond 1.2, so that single wrong points count little."""
    return (off.clamp(-1.2, 1.2) + 0.05 * off).abs()


def mean(values: Tensor, weights: Tensor) -> Tensor:
    """Weighted mean of all values."""
    return (values * weights).sum() / weights.sum().clamp(min=1.0)


def gradient_only(x: Tensor) -> Tensor:
    """Zeros with the gradient of x."""
    return x - x.detach()


def shape_loss(pictures: Tensor, target: Target, importance: Tensor, window: int | None = None) -> Tensor:
    """Error of the log depth after the best size of every picture.

    The mean of the error is taken out of the gradient: the loss changes the shape of a picture and not its level.
    pictures: log depth (images, rows, columns). importance: how much every image counts (images).
    window: so many pictures in a row were drawn together. They also have to fit after one common size, because the
    memory of the size goes from image to image inside a window.
    """
    off, enough = target.log_depth - enlarged(pictures), target.enough()
    sizes = target.sizes(off.detach())
    weight = target.weight * (enough * importance)[:, None, None]
    total = weight.flatten(1).sum(1).clamp(min=1.0)
    level = (off * weight).flatten(1).sum(1) / total

    def error(size: Tensor, level: Tensor) -> Tensor:
        return mean(soft(off - size[:, None, None] - gradient_only(level)[:, None, None]), weight)

    alone = error(sizes, level)
    if window is None:
        return alone
    common = torch.where(enough, sizes, math.nan).unflatten(0, (-1, window)).nanmedian(1).values.nan_to_num()
    level = (level * total).unflatten(0, (-1, window)).sum(1) / total.unflatten(0, (-1, window)).sum(1)
    return 0.5 * alone + 0.5 * error(common.repeat_interleave(window), level.repeat_interleave(window))


def level_loss(pictures: Tensor, target: Target, unit: Tensor) -> Tensor:
    """Keeps the pictures in the unit of the trunk. Without it, their level is free and runs away.

    unit: metres per unit of the trunk. The gradient moves all places of a picture alike.
    """
    sizes = target.sizes(target.log_depth - enlarged(pictures.detach()))
    level = pictures.flatten(1).mean(1)
    return mean(soft(sizes - torch.log(unit) - STREAM_LEVEL - gradient_only(level)), target.enough().float())


def camera_loss(seen: Tensor, clip: Clip, size: Tensor) -> Tensor:
    """How far the cameras that the network sees are from the true ones, after the best size of the whole path.

    seen: poses in the unit of the pictures (images, 4, 4), any fixed axes. size: log of the metres per unit of the
    pictures. The path has to have the same size as the pictures.
    """
    R, C, first = seen[:, :3, :3], seen[:, :3, 3], clip.true_R[0]
    true_way, true_turn = (clip.true_C - clip.true_C[0]) @ first, first.T @ clip.true_R
    way = (C - C[:1]) @ R[0].detach()
    square, true_square = (way**2).sum().clamp(min=1e-12), (true_way**2).sum().clamp(min=1e-4)
    scale = ((way * true_way).sum() / square).detach().clamp(min=0.05 * number((true_square / square) ** 0.5))
    longest = true_way.norm(dim=-1).max().clamp(min=0.5 * clip.height)
    off = (way * scale - true_way).norm(dim=-1).mean() / longest
    turn = (R[:1].transpose(1, 2) @ R - true_turn).abs().mean()
    return off + 2 * turn + 0.5 * soft(0.5 * torch.log(square) - 0.5 * torch.log(true_square) + size)


# ------------------------------------------------------------------------------------------------ stages

Loss = tuple[Tensor, dict[str, float]] | None  # loss and its parts, None for a clip without enough lidar points


def draw_together(networks: Networks, clip: Clip, first_layer: int) -> tuple[Tensor, Tensor]:
    """Pictures of all images of a clip that look at each other in all layers, and the poses of their cameras.

    Only the layers from first_layer on and the heads get a gradient.
    """
    trunk, device = networks.trunk, clip.images.device
    c = trunk.config
    cameras = clip_cameras(clip, (clip.C[1:] - clip.C[0]).norm(dim=-1).mean())[None]
    with sixteen_bits(device):
        with torch.no_grad():
            tokens = trunk.encode(clip.images)
            tokens = tokens + trunk.ray_embed(pixel_rays(clip.lens, c)).to(tokens.dtype)
            registers = trunk.register_token[0].expand(len(tokens), -1, -1)
            tokens = torch.cat([registers.to(tokens.dtype), tokens], 1)[None]
            tokens = joined_layers(trunk, tokens, cameras, range(first_layer), bits=16)[1][None]
        before, after = joined_layers(trunk, tokens, cameras, range(first_layer, c.all_layers), bits=16)
        pictures = pictures_of(trunk, before, after)
        places = trunk.layers.places.expand(len(after), -1, -1)
        x = checkpoint(networks.camera_decoder, torch.cat([before, after], -1), xpos=places, use_reentrant=False)
    seen = networks.camera_head(x[:, REGISTERS:].float(), *c.patches)
    return pictures, seen.reshape(-1, 4, 4)


def window_stage(networks: Networks, stage: Stage, clip: Clip, rng: np.random.Generator) -> Loss:
    """Loss of the first stage: shape of the pictures, path of the cameras, and unit of the network."""
    target = Target.of(clip, networks.trunk.config)
    enough = target.enough()
    if not enough.any():
        return None
    pictures, seen = draw_together(networks, clip, stage.first_layer)
    off = target.log_depth - torch.log(enlarged(pictures.exp()))
    sizes = target.sizes(off.detach())
    size = sizes[enough].median()
    importance = torch.ones_like(sizes)
    importance[-3:] = 2.0
    weight = target.weight * (importance * enough)[:, None, None]
    shape = 0.5 * mean(soft(off - sizes[:, None, None]), weight) + 0.5 * mean(soft(off - size), weight)
    unit = size + gradient_only(mean(off, weight)) - math.log(clip.height)
    cameras = camera_loss(seen, clip, size)
    loss = shape + 0.2 * cameras + 0.5 * F.relu((unit - WINDOW_LEVEL).abs() - 0.4)
    return loss, dict(shape=number(shape), cameras=number(cameras), unit=number(unit))


def stream_stage(networks: Networks, stage: Stage, clip: Clip, rng: np.random.Generator) -> Loss:
    """Loss of the second and third stage: shape and level of the pictures of the windows, and the finished pictures."""
    trunk, ruler, c, n = networks.trunk, networks.path_ruler, networks.trunk.config, len(clip.images)
    newest = np.arange(stage.images - 1, n)  # each of these images is the newest one of a window
    learning = sorted([n - 1, *rng.choice(newest[:-1], stage.windows - 1, replace=False)])
    resting = [t for t in newest if t not in learning]  # these windows only teach the local correction
    order, target = torch.tensor([*resting, *learning]), Target.of(clip, c)
    if not target[order].enough().any():
        return None

    unit = stream_unit(clip, c)
    cameras = clip_cameras(clip, unit)
    with sixteen_bits(clip.images.device):
        tokens = first_part(trunk, clip, cameras)
        with torch.no_grad():
            rest = draw_windows(trunk, tokens, cameras, resting, stage.images)
        windows = draw_windows(trunk, tokens, cameras, learning, stage.images, all_images=True)
    with torch.no_grad():
        features, context = ruler.features(clip.images)
    finished = [
        corrected(ruler, networks.local_correction, earlier_images(clip, features, context, int(t), c), picture)
        for t, picture in zip(order, [*rest, *windows[:, -1]])
    ]

    importance = 0.3 + 0.7 * order.to(unit) / (n - 1)
    importance[: len(resting)] *= 0.25
    newest_loss = shape_loss(torch.stack(finished), target[order], importance)
    drawn = torch.tensor([t - stage.images + 1 + k for t in learning for k in range(stage.images)])
    windows, target = windows.flatten(0, 1), target[drawn]
    window_loss = shape_loss(windows, target, torch.ones_like(drawn).to(unit), stage.images)
    level = level_loss(windows, target, unit)
    loss = 0.5 * newest_loss + window_loss + stage.hold * level
    return loss, dict(newest=number(newest_loss), window=number(window_loss), level=number(level))


# ------------------------------------------------------------------------------------------------ training


class RunningMean:
    """Mean of the weights over the last updates. It is better than the last state, so it is what is kept."""

    def __init__(self, weights: list[nn.Parameter]):
        self.weights = weights
        self.mean = [weight.detach().clone() for weight in weights]

    @torch.no_grad()
    def add(self, update: int) -> None:
        """Takes in the weights after an update, which are counted from 1."""
        keep = min(0.999, (1 + update) / (10 + update))
        torch._foreach_lerp_(self.mean, [weight.data for weight in self.weights], 1 - keep)

    @torch.no_grad()
    def take(self) -> None:
        """Writes the mean into the network."""
        for weight, mean_weight in zip(self.weights, self.mean):
            weight.copy_(mean_weight)


def choose_weights(networks: Networks, stage: Stage) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Switches the gradient on for everything that a stage trains. Returns the weights of Pi3X and all others."""
    trunk, window = networks.trunk, stage.first_layer < networks.trunk.config.first_layers
    parts = [trunk.layers.decoder[stage.first_layer :], trunk.layers.pose_inject_blk[3:]]
    parts += [trunk.point_decoder, trunk.point_head]
    parts += [networks.camera_decoder, networks.camera_head] if window else []
    for part in [*parts, *([] if window else [networks.local_correction])]:
        part.requires_grad_(True)
    small = [] if window else list(networks.local_correction.parameters())
    return [weight for part in parts for weight in part.parameters()], small


def train(
    loss_of: Callable[[Clip, np.random.Generator], Loss],
    weights: tuple[list[nn.Parameter], list[nn.Parameter]],
    stage: Stage,
    clips: Iterator[Clip],
    updates: int,
    seed: int,
) -> None:
    """Makes the updates of one stage. The network then holds the running mean of its weights.

    weights: of the trunk and of the local correction. seed: number of the first clip.
    """
    device = weights[0][0].device
    groups = [dict(params=w, highest=r) for w, r in zip(weights, (stage.rate, CORRECTION_RATE)) if w]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.02, betas=(0.9, 0.99), fused=device.type == "cuda")
    running, progress, lengths = RunningMean([*weights[0], *weights[1]]), Progress(), []
    for update in range(1, updates + 1):
        falling = 0.5 * (1 + math.cos(math.pi * min(1.0, update / stage.planned)))
        for group in optimizer.param_groups:
            group["lr"] = group["highest"] * min(1.0, update / WARM_UP) * (0.95 * falling + 0.05)
        result = loss_of(next(clips).to(device), np.random.default_rng(seed + 7 * update))
        if result is None:
            continue
        result[0].backward()
        length = float(nn.utils.clip_grad_norm_(weights[0], 1.0))
        nn.utils.clip_grad_norm_(weights[1], 1.0)
        limit = 8 * np.median(lengths[-200:]) if len(lengths) > 50 else math.inf
        if math.isfinite(length):
            lengths.append(length)
        if length < limit:  # one strange clip must not spoil the weights
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        running.add(update)
        progress.add(**result[1], gradient=length)
    progress.show()
    running.take()


@torch.no_grad()
def newest_picture(networks: Networks, stage: Stage, clip: Clip) -> Tensor:
    """Finished picture of the newest image of a clip (rows, columns)."""
    if stage.first_layer < networks.trunk.config.first_layers:
        return draw_together(networks, clip, stage.first_layer)[0][-1]
    trunk, last = networks.trunk, len(clip.images) - 1
    cameras = clip_cameras(clip, stream_unit(clip, trunk.config))
    with sixteen_bits(clip.images.device):
        picture = draw_windows(trunk, first_part(trunk, clip, cameras), cameras, [last], stage.images)[0]
    view = earlier_images(clip, *networks.path_ruler.features(clip.images), last, trunk.config)
    return corrected(networks.path_ruler, networks.local_correction, view, picture)


def validate(networks: Networks, stage: Stage, drives: list[Drive], number: int = 6) -> None:
    """Prints the mean height error of the ground 2 to 12 m ahead after the best size of every picture."""
    device, errors = next(networks.trunk.parameters()).device, {drive.name: [] for drive in drives}
    for drive, clip in validation_clips(drives, number):
        picture, clip = newest_picture(networks, stage, clip.to(device)), clip.to(device)
        rays = Lens(clip.lens, networks.trunk.config.image_size).grid(HEIGHT, WIDTH)[1]
        down = -(rays @ torch.tensor(drive.up, dtype=torch.float32, device=device))
        depth = clip.depth[-1]
        ground = (depth > 2) & (depth < 12) & ((drive.camera_height - depth * down).abs() < 0.8)
        if ground.sum() > FEWEST_GROUND:
            off = (torch.log(depth) - enlarged(picture[None])[0])[ground]
            height = ((torch.exp(off.median() - off) - 1).abs() * (depth * down)[ground]).mean()
            errors[drive.name].append(100 * float(height))
    means = {name: np.mean(values) for name, values in errors.items() if values}
    for name, value in means.items():
        print(f"  {name:24s} {value:5.2f} cm")
    if means:
        print(f"  validation: height error of the shape {np.mean(list(means.values())):.2f} cm on average")


@torch.no_grad()
def write_looks(trunk: TwoPartTrunk, drives: list[Drive], file: Path) -> None:
    """Looks of 40 images of every drive, as network.GroundWeights compares them: upper and lower half of an image."""
    device, looks = next(trunk.parameters()).device, []
    for drive in drives:
        for i in np.unique(np.linspace(0, len(drive) - 1, LOOKS_PER_DRIVE).astype(int)):
            image = torch.from_numpy(drive.image(i)).to(device).permute(2, 0, 1)[None].float() / 255
            with sixteen_bits(device):
                patches = trunk.encode(image)[0].float().unflatten(0, trunk.config.patches)
            halves = patches[: len(patches) // 2], patches[len(patches) // 2 :]
            look = torch.cat([F.normalize(half.mean((0, 1)), dim=-1) for half in halves]) / 2**0.5
            looks.append(look.half().cpu().numpy())
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, x=np.stack(looks))
    print(f"{file}: {len(looks)} looks of {len(drives)} drives")


def main() -> None:
    """Runs one stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=[*STAGES, "looks"])
    add_arguments(parser, output="file for the trained weights (.pt), or for the looks (.npz)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    networks = load_networks(args.pi3x, args.start, Config(rounds=RULER_ROUNDS), args.device)
    sources, validation = find_drives(args)
    if args.stage == "looks":
        write_looks(networks.trunk, [source.drive for source in sources], args.output)
        return
    stage = STAGES[args.stage]
    if args.stage != "window" and "path_ruler" not in networks.loaded:
        parser.error("this stage needs a path ruler. Give one with --start, for example treadmap.safetensors")

    weights = choose_weights(networks, stage)
    before = [weight.detach().cpu().clone() for weight in weights[0]] if args.stage == "window" else []
    seed = stage.first_clip + CLIPS_PER_SEED * args.seed
    clips = clip_stream(sources, CHANGES, seed, FAVOUR)
    loss = partial(window_stage if args.stage == "window" else stream_stage, networks, stage)
    train(loss, weights, stage, clips, args.updates or stage.updates, seed)
    with torch.no_grad():
        for weight, old in zip(weights[0], before):
            weight.lerp_(old.to(weight), 1 - SHARE_KEPT)
    save_weights(args.output, trunk=networks.trunk, local_correction=networks.local_correction)
    validate(networks, stage, validation)


if __name__ == "__main__":
    main()
