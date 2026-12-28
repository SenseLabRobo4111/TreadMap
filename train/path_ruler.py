#!/usr/bin/env python3
"""Trains the path ruler on the pictures of the finished trunk.

    python train/path_ruler.py --drives drives/ --start treadmap.safetensors weights/window.pt weights/eight.pt \\
        --output weights/ruler.pt

In every clip, the trunk draws three images. The lidar tells the true size of each picture. The picture then gets a
wrong size on purpose, and the ruler has to find how far it is off. It tries 25 rough or 25 fine sizes. Half of
the clips use the true path with a small shake of the cameras, the other half the own path of the vehicle.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clips import IMAGES, Changes, Clip, clip_stream, earlier_images, validation_clips
from common import Networks, Progress, add_arguments, find_drives, load_networks, number, save_weights, sixteen_bits
from pictures import FEWEST_GROUND, Target, clip_cameras, draw_windows, enlarged, first_part, stream_unit

from treadmap.config import Config
from treadmap.drive import Drive
from treadmap.rulers import PathRuler, StandingPlane, View
from treadmap.stream import on_patches

UPDATES = 1500
RATE = 1.5e-4  # highest learning rate
WARM_UP = 100  # updates over which the learning rate rises
CHANGES = Changes(gaps=(0.40, 0.70), lens=0.5)
FIRST_CLIP, CLIPS_PER_SEED = 777_000, 1_000_000  # numbers of the clips

PLACES = 1200  # that are compared in one round
SHAKE = 0.12  # error of the attitude of every camera on the true path, degrees
WIDTH_OF_ANSWER = (0.03, 0.012)  # the answer is a bell curve over the 25 sizes, for the rough and the fine ones
WEIGHT_OF_ERROR = (3.0, 10.0)  # weight of the error of the size, for the rough and the fine ones


def true_sizes(pictures: Tensor, target: Target) -> Tensor:
    """Size of every picture by the lidar on the ground, log of the metres per unit (images). nan without ground."""
    sizes = pictures.new_full((len(pictures),), math.nan)
    for t, off in enumerate(target.log_depth - enlarged(pictures)):
        if target.ground[t].sum() > FEWEST_GROUND:
            sizes[t] = off[target.ground[t]].median()
    return sizes


def on_true_path(clip: Clip, rng: np.random.Generator) -> Clip:
    """The clip with the cameras of the true path in place of the own one. Their attitudes are shaken a little."""
    shake = Rotation.from_rotvec(rng.normal(0, SHAKE, (len(clip.R), 3)), degrees=True).as_matrix()
    return replace(clip, R=clip.true_R @ torch.from_numpy(shake).to(clip.true_R), C=clip.true_C)


@torch.no_grad()
def draw(networks: Networks, clip: Clip, newest: list[int]) -> tuple[Tensor, Tensor]:
    """Pictures of some images of a clip, each from a window of its own, and their true sizes."""
    trunk = networks.trunk
    cameras = clip_cameras(clip, stream_unit(clip, trunk.config))
    with sixteen_bits(clip.images.device):
        pictures = draw_windows(trunk, first_part(trunk, clip, cameras), cameras, newest, trunk.config.window)
    return pictures, true_sizes(pictures, Target.of(clip, trunk.config)[newest])


def round_loss(ruler: PathRuler, view: View, picture: Tensor, wrong: float, fine: int) -> tuple[Tensor, float] | None:
    """Loss of one round of the ruler, and how far it is off. None if there is too little to compare.

    picture: log depth in metres with the rows and columns of the features. wrong: its size is too large by this
    (log). fine: 0 for the rough sizes, 1 for the fine ones.
    """
    if len(view.earlier) < 2:
        return None
    index, points, weights, places = ruler.choose(view, picture, PLACES)
    if places < ruler.config.places_min:
        return None
    curve = ruler.curve(ruler.agreement(view, index, points, weights, fine), fine)
    size, log_error, _ = ruler.curve.peak(curve, fine)
    answer = torch.softmax(-0.5 * ((ruler.curve.sizes[fine] + wrong) / WIDTH_OF_ANSWER[fine]) ** 2, 0)
    off = (size + wrong).abs().clamp(max=0.3)
    likelihood = off.detach() * torch.exp(-log_error) + log_error  # of a Laplace distribution with this error
    loss = -(answer * torch.log_softmax(curve, 0)).sum() + 0.3 * likelihood + WEIGHT_OF_ERROR[fine] * off
    return loss, number(off)


def clip_loss(networks: Networks, clip: Clip, rng: np.random.Generator) -> tuple[Tensor, dict[str, float]] | None:
    """Mean loss of three images of a clip, and the error of the size by the kind of sizes and path."""
    ruler, c = networks.path_ruler, networks.path_ruler.config
    newest = [IMAGES - 1, int(rng.integers(8, 11)), int(rng.integers(4, 8))]
    pictures, sizes = draw(networks, clip, newest)
    own_path = rng.random() < 0.5
    along = clip if own_path else on_true_path(clip, rng)
    fine = int(rng.random() < 0.6)
    wrong = rng.uniform(-0.38, 0.38, 3) if not fine else np.clip(rng.normal(0, 0.05, 3), -0.11, 0.11)
    features, context = ruler.features(clip.images)
    losses, off = [], []
    for t, picture, size, by in zip(newest, pictures, sizes, wrong):
        if torch.isfinite(size):
            metres = F.interpolate((picture + size + by)[None, None], size=c.feature_size, mode="area")[0, 0]
            result = round_loss(ruler, earlier_images(along, features, context, t, c), metres, float(by), fine)
            if result:
                losses.append(result[0])
                off.append(result[1])
    if not losses:
        return None
    kind = "rough" if not fine else "fine, own path" if own_path else "fine, true path"
    values = dict.fromkeys(("rough", "fine, own path", "fine, true path"), math.nan)
    return torch.stack(losses).mean(), {**values, kind: float(np.mean(off))}


def train(networks: Networks, clips: Iterator[Clip], updates: int, seed: int) -> None:
    """Makes the updates."""
    ruler, rng, progress = networks.path_ruler, np.random.default_rng(seed), Progress()
    device, weights = next(ruler.parameters()).device, list(ruler.requires_grad_(True).parameters())
    optimizer = torch.optim.AdamW(weights, lr=RATE, weight_decay=1e-3)
    for update in range(updates):
        result = clip_loss(networks, next(clips).to(device), rng)
        if result is None:
            continue
        optimizer.zero_grad()
        result[0].backward()
        nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        for group in optimizer.param_groups:
            group["lr"] = RATE * min(1, (update + 1) / WARM_UP) * 0.5 * (1 + math.cos(math.pi * update / updates))
        progress.add(**result[1])
    progress.show()


@torch.no_grad()
def validate(networks: Networks, drives: list[Drive], number: int = 14) -> None:
    """Prints how far the complete reading is off on the own path, as on a drive with its three rounds."""
    ruler, c, errors = networks.path_ruler, networks.path_ruler.config, {drive.name: [] for drive in drives}
    for drive, clip in validation_clips(drives, number):
        clip = clip.to(next(ruler.parameters()).device)
        pictures, sizes = draw(networks, clip, [IMAGES - 1])
        view = earlier_images(clip, *ruler.features(clip.images), IMAGES - 1, c)
        plane = StandingPlane(view.lens, view.up, view.height, c)
        level = plane.mean(plane.guess - on_patches(pictures[0], c))
        metres = F.interpolate((pictures + level)[None], size=c.feature_size, mode="area")[0, 0]
        if torch.isfinite(sizes[0]):
            errors[drive.name].append(float(level + ruler(view, metres).size - sizes[0]))
    means = {name: np.abs(off).mean() for name, off in errors.items() if off}
    for name, value in means.items():
        print(f"  {name:24s} middle {np.median(errors[name]):+.3f}, mean error {value:.3f}")
    if means:
        print(f"  validation: size off by {np.mean(list(means.values())):.3f} on average")


def main() -> None:
    """Trains, writes the weights and prints the error on the validation drives."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser, output="file for the trained weights (.pt)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    networks = load_networks(args.pi3x, args.start, Config(), args.device)
    if "path_ruler" not in networks.loaded:
        print("The path ruler starts with random numbers. The released one was trained longer, see README.md")
    sources, validation = find_drives(args)
    clips = clip_stream(sources, CHANGES, FIRST_CLIP + CLIPS_PER_SEED * args.seed)
    train(networks, clips, args.updates or UPDATES, args.seed)
    save_weights(args.output, path_ruler=networks.path_ruler)
    validate(networks, validation)


if __name__ == "__main__":
    main()
