"""Adds the traversability head to the weights of TreadMap, so that one file holds the complete network.

python scripts/pack_traversability.py --head v0.pt v1.pt v2.pt --directions eye_basis.npz --weights treadmap.safetensors
    --out treadmap_with_head.safetensors

--head: files of the training, one for every network of the head. Weights that only the training needs are left out.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treadmap.traversability import TraversabilityHead

# maps of the training that the released head reads, in their order there
USED = [0, 1, 7, 8, 11, 12, 13, 14, 16, 20, 21, 22, 23, 24, 25, 26, 27]
NAMES = [  # name in the training -> name in the release
    (r"h\.stem\.", "ground_in."),
    (r"h\.body\.(\d)\.a\.", r"blocks.\1.first."),
    (r"h\.body\.(\d)\.b\.", r"blocks.\1.second."),
    (r"h\.body\.(\d)\.n1\.", r"blocks.\1.norm."),
    (r"h\.body\.(\d)\.n2\.", r"blocks.\1.middle."),
    (r"h\.norm\.", "norm."),
    (r"h\.dense\.", "repair."),
    (r"h\.mlp\.0\.", "judge.0."),
    (r"h\.mlp\.3\.", "judge.2."),
    (r"h\.mlp\.5\.", "judge.4."),
    (r"e\.1\.", "patches_in.0."),
    (r"e\.3\.", "patches_in.2."),
    (r"p\.a\.", "picture.inlet."),
    (r"p\.b\.", "picture.join."),
    (r"p\.r\.(\d)\.0\.", r"picture.blocks.\1.norm."),
    (r"p\.r\.(\d)\.2\.", r"picture.blocks.\1.first."),
    (r"p\.r\.(\d)\.4\.", r"picture.blocks.\1.second."),
    (r"l\.1\.", "picture_in.0."),
    (r"l\.3\.", "picture_in.2."),
]


def one_network(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Weights of a network of the head under their names in the release."""
    unused = [k for k in range(len(state["h.mask"])) if k not in USED]
    if state["h.mask"][USED].min() != 1 or state["h.mask"][unused].max() != 0:
        raise ValueError("this network reads other maps than the released head")
    out = {}
    for name, weight in state.items():
        for old, new in NAMES:
            if re.match(old, name):
                out[re.sub("^" + old, new, name)] = weight.float()
    out["ground_in.weight"] = out["ground_in.weight"][:, USED].clone()
    for name in ("repair.weight", "repair.bias", "judge.4.weight", "judge.4.bias"):
        out[name] = out[name][:1].clone()  # the other outputs served the training only
    return out


def head_state(files: list[Path], directions: Path) -> dict[str, Tensor]:
    """State of the complete head."""
    state = {}
    for k, file in enumerate(files):
        network = one_network(torch.load(file, map_location="cpu")["net"])
        state.update({f"networks.{k}.{name}": weight for name, weight in network.items()})
    with np.load(directions) as basis:
        state["patch_mean"] = torch.from_numpy(basis["m"].astype(np.float32))
        state["patch_directions"] = torch.from_numpy(basis["V"].astype(np.float32))
    TraversabilityHead(len(files)).load_state_dict(state)  # fails if anything is missing
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--head", type=Path, nargs="+", required=True)
    parser.add_argument("--directions", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, help="released file without the head. Without it, only the head is written"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    head = {
        f"traversability.{name}": weight.contiguous() for name, weight in head_state(args.head, args.directions).items()
    }
    tensors = load_file(args.weights) if args.weights else {}
    save_file({**tensors, **head}, args.out)
    count = sum(weight.numel() for name, weight in head.items() if ".networks." in name)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.0f} MB, the head has {count / 1e6:.2f} million weights")


if __name__ == "__main__":
    main()
