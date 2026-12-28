"""Joins all trained weights into one file for TreadMap.from_pretrained.

python scripts/pack_weights.py --pi3x Pi3X --states trunk_a.pt trunk_b.pt --path-ruler ruler.pt --memory memory.pt
    --looks looks.npz --out treadmap.safetensors

The file holds, for every weight of the trunk that was trained, the difference to the released weights of Pi3X in
half precision, so it is of no use without them. It also holds the path ruler, the local correction, the filters of
the memory and the looks of the training images. The weights stand under the licence of Pi3X (CC BY-NC 4.0).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treadmap.config import Config
from treadmap.local import LocalCorrection
from treadmap.memory import SizeMemory
from treadmap.rulers import PathRuler

# Beginning of a name in the files of the training -> beginning of the name in the release. Weights whose names
# already begin as in the release keep them, all others are left out.
TRUNK = {
    "net.decoder.": "trunk.layers.decoder.",
    "net.pose_inject_blk.": "trunk.layers.pose_inject_blk.",
    "net.point_decoder.": "trunk.point_decoder.",
    "net.point_head.": "trunk.point_head.",
}
LOCAL = {
    "bend.i.": "local_correction.net.inlet.",
    "bend.a.": "local_correction.net.fine.",
    "bend.b.": "local_correction.net.middle.",
    "bend.m.": "local_correction.net.coarse.",
    "bend.d1.": "local_correction.net.to_middle.",
    "bend.d2.": "local_correction.net.to_coarse.",
    "bend.u1.": "local_correction.net.join_middle.",
    "bend.u2.": "local_correction.net.join_fine.",
    "bend.e.": "local_correction.net.middle_out.",
    "bend.f.": "local_correction.net.fine_out.",
    "bend.o.": "local_correction.net.outlet.",
}
PATH_RULER = {
    "a.": "path_ruler.features.inlet.",
    "b.": "path_ruler.features.blocks.",
    "f.": "path_ruler.features.outlet.",
    "w.": "path_ruler.weigh.",
    "lt": "path_ruler.curve.sharpness",
    "tp": "path_ruler.curve.tilt_cost",
    "gain": "path_ruler.curve.gain",
    "mix.": "path_ruler.curve.join.",
    "sd.": "path_ruler.curve.error.",
}
FILTER = {
    "b.": "noise.",
    "ql": "links.noise",
    "qs": "links.slope",
    "qg": "links.gap_noise",
    "nu": "softness",
    "po": "path_offset",
}


def renamed(state: dict[str, Tensor], names: dict[str, str]) -> dict[str, Tensor]:
    """The weights that names knows, under their names in the release."""
    out = {}
    for name, weight in state.items():
        if name.startswith(tuple(names.values())):
            out[name] = weight
            continue
        for old, new in names.items():
            if name.startswith(old):  # the layers of a residual block were called f
                out[new + re.sub(r"(^|\.)f\.", r"\1layers.", name[len(old) :])] = weight
    return out


def read(path: str) -> dict:
    """Weights of a file of the training."""
    return torch.load(path, map_location="cpu", weights_only=True)


def trunk_changes(states: list[str], pi3x: Path) -> dict[str, Tensor]:
    """Trained minus released weights in half precision. What is in several files is taken from the last one."""
    trained: dict[str, Tensor] = {}
    for path in states:
        trained.update(renamed(read(path), TRUNK))
    changes = {}
    with safe_open(pi3x / "model.safetensors", "pt") as released:
        for name, weight in trained.items():
            own = name.removeprefix("trunk.").removeprefix("layers.")
            changes[name] = (weight.float() - released.get_tensor(own).float()).half()
    return changes


def small_parts(states: list[str], path_ruler: str, memory: str) -> dict[str, Tensor]:
    """Path ruler, local correction and filters of the memory."""
    parts = renamed(read(path_ruler), PATH_RULER)
    parts["path_ruler.weigh.weight"] = parts["path_ruler.weigh.weight"].reshape(1, -1)
    for path in states:
        parts.update(renamed(read(path), LOCAL))
    for end in ("weight", "bias"):  # a second output is not used
        name = "local_correction.net.outlet." + end
        parts[name] = parts[name][:1]
    for i, state in enumerate(read(memory)["nets"]):
        for name, weight in renamed(state, FILTER).items():
            rows = weight[:3] if name.startswith("noise.") else weight  # noise of path, plane and contact
            parts[f"size_memory.filters.{i}.{name}"] = rows
    return parts


def check(parts: dict[str, Tensor]) -> None:
    """Every small part must fit its network exactly."""
    config = Config()
    for part, module in dict(
        path_ruler=PathRuler(config), local_correction=LocalCorrection(config), size_memory=SizeMemory(config)
    ).items():
        start = part + "."
        module.load_state_dict({k[len(start) :]: v for k, v in parts.items() if k.startswith(start)})


def main() -> None:
    """Reads the arguments and writes the file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--pi3x", type=Path, required=True, help="folder with the released weights of Pi3X")
    add("--states", nargs="+", required=True, help="trunk and local correction, the last file counts most")
    add("--path-ruler", required=True, help="weights of the path ruler")
    add("--memory", required=True, help='filters of the memory, a list of their weights under the key "nets"')
    add("--looks", required=True, help='.npz file with the looks of the training images under the key "x"')
    add("--out", type=Path, required=True)
    args = parser.parse_args()
    parts = small_parts(args.states, args.path_ruler, args.memory)
    check(parts)
    parts.update(trunk_changes(args.states, args.pi3x))
    parts["looks"] = torch.from_numpy(np.load(args.looks)["x"]).half()
    parts = {name: weight.contiguous().clone() for name, weight in sorted(parts.items())}
    save_file(parts, args.out, metadata={"format": "pt", "licence": "CC BY-NC 4.0", "needs": "Pi3X"})
    count = sum(weight.numel() for name, weight in parts.items() if name.startswith("trunk."))
    print(f"{args.out}: {len(parts)} arrays, {count / 1e6:.0f} million changed weights of the trunk")


if __name__ == "__main__":
    main()
