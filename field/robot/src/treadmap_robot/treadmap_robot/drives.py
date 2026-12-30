"""The list of drives and its results as plain files, so that nothing is lost when a program or a computer stops.

    plan.csv      made once, in random order inside every block, never changed afterwards
    results.csv   one line for every drive that was made, also for the ones that do not count
    running.json  the drive that is open now, only while it is open
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path

import yaml

PLAN = ["number", "run", "site", "block", "place", "network", "route", "points", "half_width", "seconds"]
RESULT = [
    "clock", "run", "attempt", "site", "block", "network", "route", "counts", "why_not", "arrived", "hits", "stuck",
    "taken_over", "sinkage_cm", "to_goal_m", "remark",  # what the persons say
    "planner_end", "reached_percent", "driving_s", "standing_s", "way_m", "own_to_goal_m", "guard_stops",
    "guard_reasons", "button_released", "largest_tilt", "foretold_sinkage_cm", "network_s", "key_images",
    "delay_s", "delay_95_s", "images_per_s", "waited_percent", "gpu_percent", "gpu_memory_mb", "power_w", "folder",
    "settings",  # what the programs say
]  # fmt: skip


def base_folder() -> Path:
    folder = Path(os.environ.get("TREADMAP_LOG", Path.home() / "treadmap_drives"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def points_of(route: dict) -> list[list[float]]:
    """The points of a route in sites.yaml: `points: [[8, 1.5], [24, 0]]`, or one goal as `ahead: 20, left: 1.5`."""
    points = route["points"] if "points" in route else [[route["ahead"], route["left"]]]
    points = [[float(a), float(b)] for a, b in points]
    if not points or math.hypot(*points[0]) < 1:
        raise ValueError("a route needs at least one point, and the first one lies more than 1 m from the start")
    return points


def write_points(points: list[list[float]]) -> str:
    """For the table: metres ahead and left of every point, `8 1.5 / 24 0`."""
    return " / ".join(f"{a:g} {b:g}" for a, b in points)


def read_points(text: str) -> list[list[float]]:
    return [[float(v) for v in part.split()] for part in text.split("/")]


def length_of(points: list[list[float]]) -> float:
    """Metres from the start over all points."""
    corners = [[0.0, 0.0], *points]
    return sum(math.dist(a, b) for a, b in zip(corners[:-1], corners[1:]))


def make_plan(sites_file: Path) -> list[dict]:
    """27 drives: a block is one route of a site, every network drives it once, in random order."""
    s = yaml.safe_load(sites_file.read_text())
    dice, rows = random.Random(s["seed"]), []
    for site, q in s["sites"].items():
        for block, (name, route) in enumerate(q["routes"].items(), 1):
            points = write_points(points_of(route))
            order = list(s["networks"])
            dice.shuffle(order)
            for place, network in enumerate(order, 1):
                rows.append(dict(
                    number=len(rows) + 1, run=f"{site}-{name}{place}", site=site, block=block, place=place,
                    network=network, route=name, points=points,
                    half_width=q["half_width"], seconds=q["seconds"],
                ))  # fmt: skip
    return rows


def write_safely(file: Path, text: str) -> None:
    """The file is either the old one or the new one, also if the power fails."""
    part = file.with_name(file.name + ".part")
    with open(part, "w") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    part.replace(file)


class Drives:
    """Everything that is known about the drives. All of it is in the files."""

    def __init__(self, folder: Path | None = None):
        self.folder = folder or base_folder()
        self.plan_file, self.result_file = self.folder / "plan.csv", self.folder / "results.csv"
        self.running_file = self.folder / "running.json"

    def make(self, sites_file: Path) -> list[dict]:
        if self.plan_file.exists():
            raise SystemExit(f"{self.plan_file} is there already. The list is made once and never changed.")
        rows = make_plan(sites_file)
        lines = [",".join(PLAN)] + [",".join(str(r[c]) for c in PLAN) for r in rows]
        write_safely(self.plan_file, "\n".join(lines) + "\n")
        write_safely(self.folder / "sites_used.yaml", sites_file.read_text())
        return rows

    @property
    def plan(self) -> list[dict]:
        if not self.plan_file.exists():
            return []
        with open(self.plan_file, newline="") as file:
            return list(csv.DictReader(file))

    @property
    def results(self) -> list[dict]:
        if not self.result_file.exists():
            return []
        with open(self.result_file, newline="") as file:
            return [r for r in csv.DictReader(file) if r.get("run")]

    def done(self) -> set[str]:
        """Drives with a result that counts."""
        return {r["run"] for r in self.results if r["counts"] == "yes"}

    def next(self, site: str) -> dict | None:
        done = self.done()
        return next((r for r in self.plan if r["site"] == site and r["run"] not in done), None)

    def next_after(self, row: dict, site: str) -> dict | None:
        """The drive after this one, if this one counts."""
        done = self.done() | {row["run"]}
        return next((r for r in self.plan if r["site"] == site and r["run"] not in done), None)

    def attempts(self, run: str) -> int:
        return sum(r["run"] == run for r in self.results)

    def add(self, row: dict) -> None:
        """Appends one line and makes sure that it is on the disk."""
        new = not self.result_file.exists()
        if not new:  # a line that was cut off by a power failure gets its end
            with open(self.result_file, "rb+") as file:
                file.seek(0, 2)
                if file.tell():
                    file.seek(-1, 2)
                    if file.read(1) != b"\n":
                        file.write(b"\n")
        with open(self.result_file, "a", newline="") as file:
            table = csv.DictWriter(file, RESULT)
            if new:
                table.writeheader()
            table.writerow({k: row.get(k, "") for k in RESULT})
            file.flush()
            os.fsync(file.fileno())

    # the drive that is open

    @property
    def running(self) -> dict | None:
        try:
            return json.loads(self.running_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def begin(self, row: dict) -> None:
        write_safely(self.running_file, json.dumps(row))

    def end(self) -> None:
        self.running_file.unlink(missing_ok=True)
