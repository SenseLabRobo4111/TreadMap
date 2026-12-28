#!/usr/bin/env python3
"""Records what the rulers say along the drives, and trains the filters of the memory with it.

    python train/memory.py record --drives drives/ --start weights/window.pt weights/eight.pt weights/ruler.pt \\
        --output recordings/
    python train/memory.py fit recordings/ --output weights/memory.pt

record  Runs the trained networks over two pieces of every training drive. On the second one, the wheels slip now and
        then, and the inertial unit turns away. The readings of the rulers are kept together with the true sizes: from
        the lidar for the ground that is seen, and from the places where the wheels stand later for the ground that
        carries. The validation drives are recorded from their beginning, without faults.
fit     Trains three filters with different random numbers. This needs no graphics card.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import add_arguments, find_drives, load_networks, number
from pictures import FEWEST_GROUND, enlarged

from treadmap import motion
from treadmap.config import Config
from treadmap.drive import HEIGHT, WIDTH, Drive, driven_distance
from treadmap.memory import Readings, SizeFilter, SizeMemory
from treadmap.pipeline import draw_ground
from treadmap.stream import TreadMap

PIECE, VALIDATION_PIECE = 110, 400  # key images in a recording
SHORTEST = 20  # key images, shorter recordings are not used

FILTERS, UPDATES = 3, 700
BATCH, IMAGES = 16, 90  # pieces in an update, and key images of each of them
NOISE_RATE, OTHER_RATE = 6e-3, 8e-3  # highest learning rates: noise of the rulers, all other weights
WARM_UP = 60  # updates over which the learning rates rise
OFFSET = 0.03  # spread of the offset that every ruler gets in an example, log of the size


# ------------------------------------------------------------------------------------------------ recordings


def choose_pieces(drive: Drive, keys: np.ndarray) -> list[int]:
    """Two places in the key images at which a piece begins, with few doubtful images and apart from each other."""
    last = len(keys) - PIECE
    if last <= 0:
        return [0, 0]
    rng, chosen = np.random.default_rng(1000 * len(drive.name) + len(drive)), []
    for _ in range(2):
        starts = rng.integers(0, last, 40)
        doubtful = [drive.doubtful[keys[start : start + PIECE]].mean() for start in starts]
        overlaps = [any(abs(start - other) < PIECE for other in chosen) for start in starts]
        chosen.append(int(starts[np.argmin(np.array(doubtful) + 0.5 * np.array(overlaps))]))
    return chosen


def with_faults(drive: Drive, seed: int) -> Drive:
    """A copy of the drive with a wrong own path.

    The wheels turn too far or too little on some pieces of 1 to 7 m, and the inertial unit turns away from the vehicle
    by up to 1.2 degrees per metre.
    """
    rng, driven = np.random.default_rng(seed), drive.distance
    slip, start = np.ones(len(drive) - 1), 0.0
    while start < driven[-1]:
        end = start + rng.uniform(1, 7)
        slip[(driven[:-1] >= start) & (driven[:-1] < end)] = rng.choice([rng.uniform(1.1, 2.3), rng.uniform(0.3, 0.9)])
        start = end + rng.uniform(4, 20)
    angles = np.stack([driven, driven / 2], 1) * round(rng.uniform(0, 1.2), 3)  # to the left and in pitch
    attitude = drive.attitude @ Rotation.from_euler("zy", angles, degrees=True).as_matrix()
    steps = motion.driven_steps(drive)[1] * slip[:, None]
    path = motion.joined_steps(drive.path[0], (attitude[1:] + attitude[:-1]) / 2, steps)
    return replace(drive, attitude=attitude, path=path, distance=driven_distance(path))


def true_size_seen(drive: Drive, i: int, picture: np.ndarray) -> float:
    """Size that the lidar ground gives to the picture of image i, log of metres per unit. nan without enough points.

    picture: log depth in the unit of the trunk (rows, columns of the image).
    """
    lens, up, depth = drive.lens, drive.up, drive.true_depth(i)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    down = -((x - lens[0, 2]) / lens[0, 0] * up[0] + (y - lens[1, 2]) / lens[1, 1] * up[1] + up[2])
    ground = (depth > 2) & (depth < 12) & (np.abs(drive.camera_height - depth * down) < 0.8)
    if ground.sum() <= FEWEST_GROUND:
        return math.nan
    return float(np.median(np.log(depth[ground]) - picture[ground]))


def true_size_carries(drive: Drive, i: int, picture: np.ndarray) -> float:
    """The same from the places where the wheels stand later, 1.5 to 11 camera heights further on."""
    lens, camera, height, driven = drive.lens, drive.true_camera[i], drive.camera_height, drive.true_distance
    later = np.flatnonzero((driven > driven[i] + 1.5 * height) & (driven < driven[i] + 11 * height))
    later = later[(later > i) & (later < drive.next_doubtful[i])][::2]
    if len(later) <= 3:
        return math.nan
    wheels = np.array([[0, side, -drive.origin_height] for side in (-drive.half_track, drive.half_track)])
    places = drive.true_path[later][:, None] + np.einsum("nij,kj->nki", drive.true_attitude[later], wheels)
    places = (places.reshape(-1, 3) - camera[:3, 3]) @ camera[:3, :3]
    places = places[places[:, 2] > 1.3 * height]
    x, y = (places[:, :2] / places[:, 2:] * lens[[0, 1], [0, 1]] + lens[:2, 2]).T
    inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    if inside.sum() <= 5:
        return math.nan
    drawn = picture[y[inside].astype(int), x[inside].astype(int)]
    return float(np.median(np.log(places[inside, 2]) - drawn))


@torch.no_grad()
def record(model: TreadMap, drive: Drive, keys: np.ndarray, own: Drive, file: Path) -> None:
    """Runs the method over some key images and writes all readings and the true sizes.

    own: the drive with the path that the method gets, with or without faults. The truth comes from `drive`.
    """
    rows: dict[str, list] = {}
    for key, ground in zip(keys, draw_ground(model, own, keys)):
        picture = enlarged(model.path.images[-1].picture[None])[0].cpu().numpy()
        known = not drive.doubtful[key]
        row = {name: value[0].numpy() for name, value in vars(ground.readings).items()}
        row["true_seen"] = true_size_seen(drive, key, picture) if known else math.nan
        row["true_carries"] = true_size_carries(drive, key, picture) if known else math.nan
        for name, value in row.items():
            rows.setdefault(name, []).append(value)
    arrays = {name: np.stack(values).astype(np.float32) for name, values in rows.items()}
    file.parent.mkdir(parents=True, exist_ok=True)
    unfinished = file.with_name(file.name + ".part")
    with open(unfinished, "wb") as out:
        np.savez(out, keys=keys, **arrays)
    unfinished.replace(file)  # a file with the right name is always complete
    off = np.nanmean(np.abs(arrays["path"] - arrays["true_seen"]))
    print(f"{file.stem}: {len(keys)} key images, the path ruler is off by {off:.3f} on average", flush=True)


def record_drives(args: argparse.Namespace) -> None:
    """Makes all recordings. Those that are already there are left out."""
    config = Config()
    networks = load_networks(args.pi3x, args.start, config, args.device)
    if not {"trunk", "path_ruler"} <= networks.loaded:
        sys.exit("The recordings need the trained trunk and the path ruler, see --start")
    model = TreadMap(networks.trunk, networks.path_ruler, SizeMemory(config), networks.local_correction, config)
    sources, validation = find_drives(args)
    jobs = []
    for drive in [source.drive for source in sources]:
        keys = motion.key_images(drive)
        whole, faulty = choose_pieces(drive, keys)
        wrong = with_faults(drive, seed=sum(map(ord, drive.name)) % 10007)
        jobs.append((drive, keys[whole : whole + PIECE], drive, f"training/{drive.name}.npz"))
        jobs.append((drive, keys[faulty : faulty + PIECE], wrong, f"training/{drive.name}_faults.npz"))
    for drive in validation:
        jobs.append((drive, motion.key_images(drive)[:VALIDATION_PIECE], drive, f"validation/{drive.name}.npz"))
    for drive, keys, own, name in jobs[: args.first]:
        if not (args.output / name).exists():
            record(model, drive, keys, own, args.output / name)


# ------------------------------------------------------------------------------------------------ filters


@dataclass
class Recording:
    """Readings and true sizes of n key images. In a batch, all arrays have an axis of pieces in front."""

    readings: Readings
    true_seen: Tensor
    true_carries: Tensor

    @classmethod
    def load(cls, file: Path) -> Recording:
        """Reads a file of record()."""
        with np.load(file) as data:
            arrays = {name: torch.from_numpy(data[name]) for name in data.files if name != "keys"}
        seen, carries = arrays.pop("true_seen"), arrays.pop("true_carries")
        return cls(Readings(**arrays), seen, carries)

    def __len__(self) -> int:
        return self.true_seen.shape[-1]

    def map(self, change: Callable[[Tensor], Tensor]) -> Recording:
        """The recording after the same change of all arrays."""
        readings = Readings(**{name: change(value) for name, value in vars(self.readings).items()})
        return Recording(readings, change(self.true_seen), change(self.true_carries))

    @staticmethod
    def batch(pieces: list[Recording]) -> Recording:
        """Several recordings of the same length as one."""
        rows = [[*vars(piece.readings).values(), piece.true_seen, piece.true_carries] for piece in pieces]
        *readings, seen, carries = [torch.stack(arrays) for arrays in zip(*rows)]
        return Recording(Readings(*readings), seen, carries)


def disturbed(piece: Recording, rng: np.random.Generator) -> Recording:
    """The recording as another vehicle could have made it on other ground.

    Every ruler gets a small offset. In one of four examples, the wheels stand deeper than they did. In three of ten,
    the wheels turn too far or too little for a while. The path then reads too much or too little, and the touched
    places partly go with it.
    """
    r, n = piece.readings, len(piece)
    by_path, by_plane, by_contact = rng.normal(0, 1, 3) * OFFSET
    path, plane, contact, carries = r.path + by_path, r.plane + by_plane, r.contact + by_contact, piece.true_carries
    if rng.random() < 0.25:
        deepest, places = float(rng.uniform(0, 0.3)), max(2, n // 15)
        along = np.interp(np.arange(n), np.linspace(0, n - 1, places), rng.normal(1, 0.25, places))
        deeper = torch.from_numpy((deepest * along).clip(0, 0.45).astype(np.float32))
        plane, contact, carries = plane + deeper, contact + deeper[:, None], carries + deeper
    if rng.random() < 0.3:
        start, length = int(rng.integers(0, max(1, n - 8))), int(rng.integers(5, 30))
        slip = np.zeros(n, np.float32)
        slip[start : start + length] = np.log(rng.choice([rng.uniform(1.1, 1.8), rng.uniform(0.4, 0.9)]))
        # The path ruler looks back over several images, so the slip comes and goes slowly.
        slip = np.convolve(np.r_[np.zeros(6), slip], np.ones(7) / 7, "valid").astype(np.float32)
        path, contact = path + torch.from_numpy(slip), contact + 0.6 * torch.from_numpy(slip)[:, None]
    return Recording(replace(r, path=path, plane=plane, contact=contact), piece.true_seen, carries)


def draw_batch(recordings: list[Recording], rng: np.random.Generator) -> Recording:
    """Some disturbed pieces for one update. Longer recordings are drawn more often."""
    chances = np.array([len(piece) for piece in recordings], float)
    chances /= chances.sum()
    pieces = [disturbed(recordings[int(rng.choice(len(recordings), p=chances))], rng) for _ in range(BATCH)]
    images = min(IMAGES, *[len(piece) for piece in pieces])
    starts = [int(rng.integers(0, len(piece) - images + 1)) for piece in pieces]
    return Recording.batch([piece.map(lambda x, a=a: x[a : a + images]) for piece, a in zip(pieces, starts)])


def run_filter(one: SizeFilter | SizeMemory, readings: Readings) -> Tensor:
    """Results of a filter on some pieces (pieces, images, 4), see SizeFilter.forward."""
    one.reset()
    images = readings.path.shape[1]
    each = (Readings(**{name: value[:, t] for name, value in vars(readings).items()}) for t in range(images))
    return torch.stack([one(image) for image in each], 1)


def filter_loss(result: Tensor, batch: Recording) -> tuple[Tensor, tuple[float, float]]:
    """Error of both sizes and the likelihood of the expected errors. Also returns the mean error of both sizes.

    result: of run_filter. The first two images do not count.
    """
    loss, errors = result.new_zeros(()), []
    for k, true in enumerate((batch.true_seen, batch.true_carries)):
        known = torch.isfinite(true)
        known[:, :2] = False
        off, log_error = (result[..., k] - true.nan_to_num())[known], result[..., 2 + k].clamp(-5, 1)[known]
        size = F.smooth_l1_loss(off, torch.zeros_like(off), beta=0.03, reduction="none")
        likelihood = (off.abs() * torch.exp(-log_error)).clamp(max=20) + log_error  # of a Laplace distribution
        loss = loss + (6 * size + 0.03 * likelihood).sum() / known.sum().clamp(min=1)
        errors.append(number(off.abs().sum() / known.sum().clamp(min=1)))
    return loss, tuple(errors)


def fit(recordings: list[Recording], seed: int, updates: int = UPDATES) -> SizeFilter:
    """Trains one filter."""
    rng, one, errors = np.random.default_rng(seed), SizeFilter(Config()), []
    others = [weight for name, weight in one.named_parameters() if not name.startswith("noise.")]
    groups = [dict(params=one.noise.parameters(), lr=NOISE_RATE), dict(params=others, lr=OTHER_RATE)]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.03)
    for update in range(updates):
        batch = draw_batch(recordings, rng)
        loss, off = filter_loss(run_filter(one, batch.readings), batch)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(one.parameters(), 1.0)
        optimizer.step()
        rate = min(1, (update + 1) / WARM_UP) * 0.5 * (1 + math.cos(math.pi * update / updates))
        for group, highest in zip(optimizer.param_groups, (NOISE_RATE, OTHER_RATE)):
            group["lr"] = highest * rate
        errors.append(off)
        if (update + 1) % 100 == 0 or update + 1 == updates:
            seen, carries = np.mean(errors[-100:], 0)
            print(f"  update {update + 1:4d}: seen ground off by {seen:.4f}, carrying {carries:.4f}", flush=True)
    return one


@torch.no_grad()
def validate(memory: SizeMemory, folder: Path) -> None:
    """Prints the mean error of both sizes on the recordings of the validation drives."""
    means = []
    for file in sorted(folder.glob("*.npz")):
        piece = Recording.batch([Recording.load(file)])
        result = run_filter(memory, piece.readings)
        true = torch.stack([piece.true_seen, piece.true_carries], -1)
        means.append((result[0, 8:, :2] - true[0, 8:]).abs().nanmean(0).tolist())
        print("  {:24s} seen {:.3f}, carrying {:.3f}".format(file.stem, *means[-1]))
    if means:
        print("  validation: seen {:.4f}, carrying {:.4f} on average".format(*np.nanmean(means, 0)))


def fit_filters(args: argparse.Namespace) -> None:
    """Trains all filters and writes them into one file."""
    recordings = [Recording.load(file) for file in sorted((args.recordings / "training").glob("*.npz"))]
    recordings = [piece for piece in recordings if len(piece) >= SHORTEST]
    memory = SizeMemory(Config(), FILTERS)
    for k in range(FILTERS):
        print(f"filter {k + 1} of {FILTERS}, {len(recordings)} recordings")
        memory.filters[k] = fit(recordings, 100 * args.seed + k, args.updates or UPDATES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(nets=[one.state_dict() for one in memory.filters]), args.output)
    validate(memory, args.recordings / "validation")


def main() -> None:
    """Records or trains."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("record", help="runs the trained networks over the drives")
    add_arguments(step, output="folder for the recordings")
    step.add_argument("--first", type=int, metavar="N", help="only the first N recordings, for a trial")
    step.set_defaults(run=record_drives)
    step = steps.add_parser("fit", help="trains the filters")
    step.add_argument("recordings", type=Path, help="folder that record has written")
    step.add_argument("--output", type=Path, required=True, help="file for the weights (.pt)")
    step.add_argument("--seed", type=int, default=0, help="other random numbers")
    step.add_argument("--updates", type=int, help="fewer updates than usual, for a trial")
    step.set_defaults(run=fit_filters)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
