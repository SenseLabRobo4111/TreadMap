#!/usr/bin/env python3
"""Runs TreadMap on prepared drives and writes one result for each of them.

    python scripts/run.py drives/ --weights treadmap.safetensors --output results/

`drives` are files in the open format, or folders with such files. docs/DATA.md explains them and the results. A drive
whose result is already there is left out. scripts/evaluate.py judges the results if the drives have lidar depth. A
trial with --first 5 gets the name <drive>_first5.npz and is not judged.

Before a drive starts, the images check its gyroscope and give its direction of travel. This takes up to a minute.

With --vehicle scout, the result also says where in front of the camera a vehicle of this size can drive.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treadmap import Drive, TreadMap, motion, run_drive
from treadmap.stream import PI3X, WEIGHTS
from treadmap.traversability import SCOUT, SCOUT_MINI, WARTHOG, VehicleSize

VEHICLES = {"warthog": WARTHOG, "scout": SCOUT, "scout_mini": SCOUT_MINI}


def drive_files(places: list[Path]) -> list[Path]:
    """All drive files, from files and folders."""
    files = []
    for place in places:
        found = sorted(place.glob("*.npz")) if place.is_dir() else [place]
        if not found or not found[0].exists():
            sys.exit(f"There is no drive in {place}")
        files += found
    return files


def ready_drive(file: Path, directions: Path | None) -> Drive:
    """The drive with its own path. directions: folder with directions of travel, see --directions."""
    known = directions / f"{file.stem}.npy" if directions else None
    if known and not known.exists():
        print(f"{file.stem}: {known} is not there, the direction of travel is found from the images")
        known = None
    return motion.prepare(Drive.load(file), np.load(known) if known else None, check_gyroscope=True)


def vehicle_size(text: str) -> VehicleSize:
    """A known vehicle, or one from seven numbers in the order of VehicleSize."""
    if text in VEHICLES:
        return VEHICLES[text]
    try:
        return VehicleSize(*(float(number) for number in text.split(",")))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"{text} is neither one of {', '.join(VEHICLES)} nor seven numbers") from None


def main() -> None:
    """Runs the method over all drives that have no result yet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("drives", type=Path, nargs="+", help="drive files, or folders with drive files")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="weights of TreadMap, by default %(default)s")
    parser.add_argument("--pi3x", default=PI3X, help="released weights of Pi3X: a folder, or the name on Hugging Face")
    parser.add_argument("--output", type=Path, default="results", help="folder for the results")
    parser.add_argument("--directions", type=Path, help="folder with known directions of travel, <name of drive>.npy")
    parser.add_argument("--first", type=int, metavar="N", help="a short trial with the first N key images only")
    parser.add_argument(
        "--vehicle",
        type=vehicle_size,
        help="judge the ways of a vehicle: warthog, scout, scout_mini, or its length, width, wheelbase, track, wheel "
        "width, wheel diameter and clearance in metres, with commas between them",
    )
    parser.add_argument("--device", help="cuda or cpu, by default the graphics card if there is one")
    args = parser.parse_args()

    files = drive_files(args.drives)
    model = TreadMap.from_pretrained(args.weights, args.pi3x, args.device)
    for file in files:
        result = args.output / (f"{file.stem}_first{args.first}.npz" if args.first else file.name)
        if result.exists():
            print(f"{file.stem}: {result} is already there")
            continue
        drive = ready_drive(file, args.directions)
        keys = motion.key_images(drive)[: args.first]
        start = time.time()
        run_drive(model, drive, keys, progress=sys.stderr.isatty(), vehicle=args.vehicle).save(result)
        speed = len(keys) / (time.time() - start)
        print(f"{file.stem}: {len(keys)} images, {speed:.1f} per second, {result}", flush=True)


if __name__ == "__main__":
    main()
