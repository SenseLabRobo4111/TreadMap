#!/usr/bin/env python3
"""Judges the depth maps of one method by the lidar and by the wheels.

    python scripts/evaluate.py results/ --drives drives/

`results` holds one file per drive, <name of the drive>.npz, as scripts/run.py writes it: the numbers of the key images
(`keys`), the depth of the seen ground (`D`, n x 320 x 512, metres) and, if the method gives a second ground, the
logarithm of the depth of the carrying ground over the depth of the seen ground (`lc`, n). `drives` holds the prepared
drives with lidar depth, see scripts/prepare/.

The numbers are made as in the paper: one key image per 1.5 m driven counts, and of the FoMo route only the part that
is more than 15 m away from the routes of the training. Means are taken over the images of a drive, then over the
drives of a data set, then over the data sets. The intervals are 95 % intervals over pieces of 10 m. The table of single
drives in the appendix takes all key images of whole drives, that is --every 1 --whole-route.

The tables of the paper show the mean of three trainings. The released weights are the first of them, so their numbers
can differ from the tables by about 0.1 cm. README.md names two more reasons for differences.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from treadmap import metrics, motion
from treadmap.drive import Drive, map_array

MEASURES = {
    "seen": "visible ground (cm)",
    "carries": "supporting ground (cm)",
    "shape": "shape alone (cm)",
    "size": "scale (%)",
    "within_10cm": "within 10 cm (%)",
    "map": "height map (cm)",
}

# Drives of the test. The place of a drive in its row is the seed of its interval.
TEST_DRIVES = {
    "FoMo": (
        "blue_2024-11-21-10-44",
        "blue_2025-01-30-10-08",
        "blue_2025-03-10-16-59",
        "blue_2025-04-15-16-16",
        "blue_2025-05-28-11-10",
        "blue_2025-06-26-10-35",
        "blue_2025-08-20-11-25",
        "blue_2025-09-24-10-50",
        "blue_2025-10-14-11-46",
        "blue_2025-11-03-18-37",
    ),
    "RELLIS-3D": ("rellis_00001", "rellis_00003", "rellis_00004"),
    "GO": tuple(f"go_{x}" for x in "abcdefgh") + tuple(f"go_s_{x}" for x in "abcde"),
    "BotanicGarden": (
        "scout_1005_00_gray",
        "scout_1005_01_gray",
        "scout_1005_05_gray",
        "scout_1005_07_gray",
        "scout_1006_01_gray",
        "scout_1006_03_gray",
        "scout_1008_01_gray",
        "scout_1008_03_gray",
        "scout_1018_00_gray",
        "scout_1018_13_gray",
    ),
    "TAIL": ("tail_a", "tail_b", "tail_c"),
}

# The part of the FoMo route that is more than 15 m away from every other route: first and last time stamp of the
# images in microseconds. The drive of 15 April has no such part.
NEW_ROUTE = {
    "blue_2024-11-21-10-44": ((1732204111813728, 1732204370143798),),
    "blue_2025-01-30-10-08": ((1738249957163174, 1738249966033304), (1738249967300439, 1738250317308567)),
    "blue_2025-03-10-16-59": ((1741640579089884, 1741640887458728),),
    "blue_2025-04-15-16-16": (),
    "blue_2025-05-28-11-10": ((1748445255513866, 1748445480307925),),
    "blue_2025-06-26-10-35": ((1750948679341265, 1750948839870633),),
    "blue_2025-08-20-11-25": ((1755703681162851, 1755703845187631),),
    "blue_2025-09-24-10-50": ((1758725567065006, 1758725749793974),),
    "blue_2025-10-14-11-46": ((1760456943118874, 1760457112314809),),
    "blue_2025-11-03-18-37": ((1762213190027690, 1762213360359392),),
}

Values = dict[str, tuple[np.ndarray, np.ndarray]]  # for every measure the values of a drive and the metres driven


def on_new_route(name: str, times: np.ndarray) -> np.ndarray:
    """Which images of a drive lie on the part of the route that counts. times: seconds. All of them outside FoMo."""
    if name not in NEW_ROUTE:
        return np.ones(len(times), bool)
    stamps = np.round(times * 1e6).astype(np.int64)
    parts = [(stamps >= first) & (stamps <= last) for first, last in NEW_ROUTE[name]]
    return np.any(parts, 0) if parts else np.zeros(len(times), bool)


def read_result(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Key images, depth of the seen ground, and gap to the carrying ground (None if there is one ground only)."""
    with np.load(path) as file:
        gap = file["lc"] if "lc" in file.files else None
        return file["keys"], map_array(path, "D"), gap


def judge_drive(drive_file: Path, result_file: Path, every: int, whole_route: bool) -> Values | None:
    """Values of all measures on one drive. None if the drive has no truth."""
    drive = Drive.load(drive_file)
    if drive.true_path is None or drive.true_pixel is None:
        return None
    drive = motion.prepare(drive, direction=np.zeros((len(drive), 2)))  # the judge does not need the direction
    errors = metrics.score_drive(drive, *read_result(result_file))
    part = np.ones(len(errors.image), bool)
    if not whole_route:
        part = on_new_route(drive.name, drive.times[errors.image])
    chosen = np.isin(errors.image, motion.key_images(drive)[::every])
    return {m: metrics.measured(errors, m, part if m == "map" else part & chosen) for m in MEASURES}


def groups_of(names: set[str], whole_route: bool) -> dict[str, list[str]]:
    """Data sets of the test with their drives, and a last group with all other drives that were found."""
    groups = {data_set: list(drives) for data_set, drives in TEST_DRIVES.items() if names & set(drives)}
    if "FoMo" in groups and not whole_route:
        groups["FoMo"] = [name for name in groups["FoMo"] if NEW_ROUTE[name]]
    others = sorted(names - {name for drives in TEST_DRIVES.values() for name in drives})
    if others:
        groups["Other drives"] = others
    return groups


def line_of(name: str, values: Values) -> str:
    """One line about a finished drive."""
    images = len(values["seen"][0])
    means = [f"{title} {values[m][0].mean():.1f}" for m, title in MEASURES.items() if len(values[m][0])]
    return f"{name:<24} {images:5d} images | " + " | ".join(means)


def table(rows: dict[str, dict[str, metrics.Mean | None]], mean: dict[str, float]) -> str:
    """The numbers as a table, one row per data set. mean: over the data sets of the test."""
    lines = [" " * 26 + "".join(f"{title:>24}" for title in MEASURES.values())]
    for name, row in rows.items():
        cells = [f"{m.value:.1f} [{m.low:.1f}, {m.high:.1f}]" if m else "-" for m in row.values()]
        lines.append(f"{name:<26}" + "".join(f"{cell:>24}" for cell in cells))
    if mean:
        lines.append(f"{'Mean of the data sets':<26}" + "".join(f"{value:>24.1f}" for value in mean.values()))
    return "\n".join(lines)


def main() -> None:
    """Judges all drives and prints the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="folder with the results of a method")
    parser.add_argument("--drives", type=Path, nargs="+", required=True, help="folders with the prepared drives")
    parser.add_argument("--every", type=int, default=3, help="every n-th key image counts, 3 as in the paper")
    parser.add_argument("--whole-route", action="store_true", help="FoMo: whole drives, not only the new part")
    parser.add_argument("--json", type=Path, help="file for the numbers of all drives and data sets")
    parser.add_argument("--workers", type=int, default=4, help="drives that are judged at the same time")
    args = parser.parse_args()

    drive_files = {file.stem: file for folder in args.drives for file in sorted(folder.glob("*.npz"))}
    result_files = {file.stem: file for file in sorted(args.results.glob("*.npz"))}
    names = sorted(set(drive_files) & set(result_files))
    if not names:
        sys.exit(f"No drive has a result in {args.results} and a file in {', '.join(map(str, args.drives))}.")
    one_ground = sum(read_result(result_files[name])[2] is None for name in names)
    if one_ground:
        print(f"{one_ground} of {len(names)} results hold one ground only (no `lc`). It is judged as both grounds.")
    values: dict[str, Values] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(judge_drive, drive_files[n], result_files[n], args.every, args.whole_route) for n in names]
        for name, job in zip(names, jobs):
            judged = job.result()
            if judged is None:
                print(f"{name:<24} has no lidar, it cannot be judged", flush=True)
                continue
            values[name] = judged
            print(line_of(name, judged), flush=True)
    if not values:
        sys.exit("No drive could be judged.")

    nothing = {m: (np.zeros(0), np.zeros(0)) for m in MEASURES}
    groups, rows = groups_of(set(values), args.whole_route), {}
    for data_set, drives in groups.items():
        missing = [name for name in drives if name not in values]
        if missing:
            print(f"{data_set}: no result for {', '.join(missing)}, the mean is over the other drives")
        rows[data_set] = {m: metrics.mean_over_drives([values.get(n, nothing)[m] for n in drives]) for m in MEASURES}
    test = [row for data_set, row in rows.items() if data_set in TEST_DRIVES]
    mean = {
        m: float(np.mean([row[m].value for row in test if row[m]])) for m in MEASURES if any(row[m] for row in test)
    }
    print("\n" + table(rows, mean))
    if args.json:
        numbers = {name: {m: asdict(row[m]) if row[m] else None for m in row} for name, row in rows.items()}
        content = dict(every=args.every, whole_route=args.whole_route, drives=groups, numbers=numbers, mean=mean)
        args.json.write_text(json.dumps(content, indent=1) + "\n")


if __name__ == "__main__":
    main()
