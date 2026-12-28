"""What the scripts of the training share: arguments, networks with their weights, and progress on the screen."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from clips import TRAINING, VALIDATION, Source, load_drives
from pi3.models.pi3x import Pi3X
from torch import Tensor, nn

from treadmap.config import Config
from treadmap.drive import Drive
from treadmap.local import LocalCorrection
from treadmap.network import TwoPartTrunk
from treadmap.rulers import PathRuler
from treadmap.stream import PI3X, PI3X_REVISION, load_parts


def add_arguments(parser: argparse.ArgumentParser, output: str) -> None:
    """Arguments of all scripts that run the trunk. output: what the script writes."""
    add = parser.add_argument
    add("--drives", type=Path, nargs="+", required=True, help="folders with prepared drives (docs/DATA.md)")
    add("--directions", type=Path, default="directions", help="folder for the directions of travel, see README.md")
    add("--training", nargs="+", default=TRAINING, metavar="NAME", help="beginnings of the names of the drives")
    add("--validation", nargs="*", default=VALIDATION, metavar="NAME", help="the same for the validation drives")
    add("--large-images", type=Path, help="folder with the images in twice the size, see README.md")
    add("--pi3x", default=PI3X, help="released weights of Pi3X: a folder, or the name on Hugging Face")
    add("--start", type=Path, nargs="*", default=[], help="weights to start from, the last file counts most")
    add("--output", type=Path, required=True, help=output)
    add("--seed", type=int, default=0, help="other random numbers. The paper shows the mean over the seeds 0, 1 and 2")
    add("--updates", type=int, help="fewer updates than usual, for a trial")
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def find_drives(args: argparse.Namespace) -> tuple[list[Source], list[Drive]]:
    """The drives of the training and of the validation that the arguments ask for."""
    return load_drives(args.drives, args.directions, args.large_images, tuple(args.training), tuple(args.validation))


@dataclass
class Networks:
    """All networks that are trained with images. Nothing in them has a gradient until a script asks for it."""

    trunk: TwoPartTrunk
    camera_decoder: nn.Module  # part of Pi3X that returns the poses of the cameras. Only the first stage uses it
    camera_head: nn.Module
    path_ruler: PathRuler
    local_correction: LocalCorrection
    loaded: set[str]  # parts whose weights came from a file


def read_weights(file: Path, released: dict[str, Tensor]) -> dict[str, Tensor]:
    """All weights in a file, under their names in the release. released: weights of the trunk in Pi3X.

    file: from a script of this folder, or treadmap.safetensors, which only holds the changes of the trunk.
    """
    if file.suffix != ".safetensors":
        return torch.load(file, map_location="cpu", weights_only=True)
    changes, _, parts = load_parts(file)
    weights = {f"trunk.{name}": released[name] + change.float() for name, change in changes.items()}
    for part, small in parts.items():
        weights.update({f"{part}.{name}": weight for name, weight in small.items()})
    return weights


def load_networks(pi3x: str, files: list[Path], config: Config, device: str) -> Networks:
    """The networks with the weights of some files. A weight that is in several files is taken from the last one.

    What is in no file starts from Pi3X (trunk) or with random numbers (path ruler, local correction).
    """
    released = Pi3X.from_pretrained(str(pi3x), revision=PI3X_REVISION if str(pi3x) == PI3X else None)
    trunk = TwoPartTrunk(released, config)
    networks = dict(trunk=trunk, path_ruler=PathRuler(config), local_correction=LocalCorrection(config))
    weights: dict[str, Tensor] = {}
    for file in files:
        weights.update(read_weights(file, trunk.state_dict()))
    loaded = set()
    for part, network in networks.items():
        start = part + "."
        own = {name.removeprefix(start): weight for name, weight in weights.items() if name.startswith(start)}
        if own:
            unknown = network.load_state_dict(own, strict=False).unexpected_keys
            if unknown:
                raise ValueError(f"The {part} has no weights {unknown[:3]}")
            loaded.add(part)
    all_parts = Networks(
        camera_decoder=released.camera_decoder, camera_head=released.camera_head, loaded=loaded, **networks
    )
    for module in vars(all_parts).values():
        if isinstance(module, nn.Module):
            module.requires_grad_(False).eval().to(device)
    return all_parts


def save_weights(file: Path, **networks: nn.Module) -> None:
    """Writes all weights that were trained, under the names of the release. scripts/pack_weights.py reads the file."""
    trained = {
        f"{part}.{name}": weight.detach().cpu()
        for part, network in networks.items()
        for name, weight in network.named_parameters()
        if weight.requires_grad
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trained, file)
    print(f"{file}: {len(trained)} arrays, {sum(w.numel() for w in trained.values()) / 1e6:.1f} million weights")


def sixteen_bits(device: torch.device) -> torch.autocast:
    """The trunk computes with 16 bits on a graphics card, as in treadmap.network.

    The converted weights are not kept, because one that was converted without a gradient must not be used with one.
    """
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda", cache_enabled=False)


def number(value: Tensor) -> float:
    """A part of a loss as a plain number, for the screen."""
    return float(value.detach())


class Progress:
    """Prints the mean over the last 200 values of everything that is measured, once in 50 updates."""

    def __init__(self) -> None:
        self.values: dict[str, list[float]] = {}
        self.updates, self.start = 0, time.time()

    def add(self, **values: float) -> None:
        """Takes the values of one update."""
        self.updates += 1
        for name, value in values.items():
            self.values.setdefault(name, []).append(value)
        if self.updates % 50 == 0:
            self.show()

    def show(self) -> None:
        """Prints the means, the time for one update and the memory of the graphics card."""
        last = {name: np.array(values[-200:]) for name, values in self.values.items()}
        means = "  ".join(f"{name} {np.nanmean(v):.3f}" for name, v in last.items() if np.isfinite(v).any())
        seconds = (time.time() - self.start) / max(self.updates, 1)
        memory = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"update {self.updates:5d}  {means} | {seconds:.2f} s per update, {memory:.1f} GB", flush=True)
