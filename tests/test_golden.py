"""Runs drives and compares the results with those of the research code, from which the paper was written.

This needs a graphics card with 10 GB, three folders and one of two others, seen from the folder in which pytest is
started. It is skipped without them:
weights/        treadmap.safetensors, and Pi3X/ with the released weights of Pi3X
drives/         prepared drives, for example tail_c.npz (docs/DATA.md)
directions/     their directions of travel as the paper used them, <drive>.npy
golden/drives/  results of the research code with the names of the card and of the version of PyTorch, <drive>.npz,
                for a whole drive or for its first key images
research/       the results from which the numbers of the paper were made, <drive>.npz

On the same kind of card and with the same version of PyTorch, both codes have to agree. Another card or version rounds
in its own way, and the research code changes with it just as much. When two sizes fit the path almost equally well, a
rounding error decides between them, and this image moves by some percent. The mean errors of a short drive then change
by up to 0.06 cm. This is what the wide limits are for.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from test_stream import rounds_alike

from treadmap import metrics, motion
from treadmap.drive import Drive, map_array

WEIGHTS, DRIVES, DIRECTIONS = Path("weights"), Path("drives"), Path("directions")
KNOWN = [
    file
    for folder in (Path("golden/drives"), Path("research"))
    for file in sorted(folder.glob("*.npz"))
    if (DRIVES / file.name).exists() and (DIRECTIONS / f"{file.stem}.npy").exists()
]


@pytest.fixture(scope="module")
def model():
    from treadmap import TreadMap

    return TreadMap.from_pretrained(WEIGHTS, WEIGHTS / "Pi3X")


@pytest.mark.skipif(
    not (KNOWN and (WEIGHTS / "treadmap.safetensors").exists() and torch.cuda.is_available()),
    reason="needs weights/, drives/, directions/, golden/drives/ or research/, and a graphics card",
)
@pytest.mark.parametrize(
    "path", KNOWN or [None], ids=lambda path: f"{path.parent.name}-{path.stem}" if path else "none"
)
def test_drive_as_in_the_research_code(model, path):
    from treadmap import run_drive

    stored, direction = Drive.load(DRIVES / path.name), np.load(DIRECTIONS / f"{path.stem}.npy")
    drive = motion.prepare(stored, direction, check_gyroscope=True)
    known, depth = np.load(path), map_array(path, "D")
    result = run_drive(model, drive, motion.key_images(drive)[: len(known["keys"])])
    strict = rounds_alike(known)

    np.testing.assert_array_equal(result.keys, known["keys"])
    off = [np.abs(a.astype(np.float32) / b.astype(np.float32) - 1) for a, b in zip(result.depth_seen, depth)]
    gap = np.abs(result.gap - known["lc"])
    log_errors = np.abs(np.log(result.expected_error) - np.stack([known["eS"], known["eC"]], 1))
    if strict:
        assert max(image.max() for image in off) < 1e-3, "depth, one step of half precision"
        assert gap.max() < 1e-5 and log_errors.max() < 1e-4
    else:
        assert np.mean([image.mean() for image in off]) < 0.005, "depth"
        assert gap.mean() < 0.003 and log_errors.mean() < 0.01

    ours, theirs = (
        metrics.score_drive(drive, result.keys, d, g)
        for d, g in ((result.depth_seen, result.gap), (depth, known["lc"]))
    )
    everything = np.ones(len(ours.image), bool)
    for measure in ("seen", "carries", "shape"):
        a, b = (metrics.measured(errors, measure, everything)[0].mean() for errors in (ours, theirs))
        assert a == pytest.approx(b, abs=0.001 if strict else 0.1), f"{measure}, cm"
