"""Tests of the training scripts on the processor, without weights and without real drives.

A straight drive on level ground is drawn, see test_metrics.py. Its clips have to show level ground whatever is
disturbed in them. Pictures of this ground must have no loss, and a filter must be able to learn.
"""

import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import torch
from test_metrics import HEIGHT, SINKING, WIDTH, write_drive

pytest.importorskip("pi3")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import clips
import memory
import trunk
from common import save_weights
from pictures import Target, enlarged

from treadmap import motion
from treadmap.config import Config
from treadmap.drive import Drive
from treadmap.local import LocalCorrection
from treadmap.memory import SizeFilter
from treadmap.rulers import Lens

CHANGES = clips.Changes(gaps=(0.3, 0.8), way=True, colours=True)


@pytest.fixture(scope="module")
def drive(tmp_path_factory) -> Drive:
    """A drive of 26 m whose wheels sink by 3 cm."""
    drive = Drive.load(write_drive(tmp_path_factory.mktemp("drives") / "red_level.npz"))
    return motion.prepare(drive, np.zeros((len(drive), 2)))


def ground_picture(clip: clips.Clip) -> torch.Tensor:
    """Log depth of the drawn ground with the rows and columns of the trunk. The camera is 1 m above the wheels."""
    down = -(Lens(clip.lens, Config().image_size).grid(*Config().trunk_size)[1] @ clip.up)
    return torch.log(clip.height * (1 - SINKING) / down.clamp(min=1e-3))


# ------------------------------------------------------------------------------------------------ clips


def test_all_clips_show_the_same_level_ground(drive):
    source, sizes, lenses = clips.Source(drive, None), set(), set()
    for clip in islice(clips.clip_stream([source], CHANGES, first=0, workers=2), 12):
        rays = Lens(clip.lens, (HEIGHT, WIDTH)).grid(HEIGHT, WIDTH)[1]
        known = (clip.depth > 0) & (clip.depth < 8 * clip.height)
        below = (clip.depth * -(rays @ clip.up))[known]  # how far the points lie under the camera
        assert known.sum() > 1000
        assert (below / clip.height - (1 - SINKING)).abs().max() < 0.02  # a point lies anywhere in its pixel
        assert torch.linalg.det(clip.R).sub(1).abs().max() < 1e-5
        steps = clip.true_C.diff(dim=0).norm(dim=1) / clip.height
        assert 0.19 < steps.min() and steps.max() < 0.91  # one image every 0.1 m
        sizes.add(round(clip.height, 3))
        lenses.add(round(float(clip.lens[0, 0]), 1))
    assert len(sizes) > 3 and len(lenses) > 3


def test_same_numbers_give_the_same_clips(drive):
    source = clips.Source(drive, None)
    one, two = (list(islice(clips.clip_stream([source], CHANGES, first=7, workers=w), 3)) for w in (1, 4))
    for a, b in zip(one, two):
        assert torch.equal(a.images, b.images) and torch.equal(a.C, b.C) and a.height == b.height


def test_mirror_and_plain_clip(drive):
    index = clips.images_before(drive, 200, 0.5)
    np.testing.assert_array_equal(index, np.arange(145, 201, 5))
    clip = clips.make_clip(clips.Source(drive, None), index)
    assert clip.height == pytest.approx(1.0) and torch.allclose(clip.C, clip.true_C, atol=1e-5)
    np.testing.assert_allclose(clip.C[:, 0], 0.5 * np.arange(12), atol=1e-5)
    mirror = clip.mirrored()
    assert torch.equal(mirror.depth[0, :, 0], clip.depth[0, :, -1]) and mirror.lens[0, 2] == WIDTH - clip.lens[0, 2]
    for a, b in zip(vars(clip).values(), vars(mirror.mirrored()).values()):
        assert torch.equal(a, b) if torch.is_tensor(a) else a == b
    assert clips.images_before(drive, 20, 0.5) is None


# ------------------------------------------------------------------------------------------------ losses


def test_true_pictures_have_no_loss(drive):
    clip = clips.make_clip(clips.Source(drive, None), clips.images_before(drive, 200, 0.5))
    target, unit = Target.of(clip, Config()), torch.tensor(3.0)
    size = torch.log(unit) + trunk.STREAM_LEVEL
    pictures = (ground_picture(clip) - size).expand(12, -1, -1).clone().requires_grad_(True)
    assert target.enough().all() and target.ground.sum() > 0.5 * target.known.sum()
    off = target.log_depth - enlarged(pictures.detach())
    assert torch.allclose(target.sizes(off), size, atol=1e-3)
    assert trunk.level_loss(pictures, target, unit) < 1e-3
    assert trunk.shape_loss(pictures, target, torch.ones(12), window=4) < 5e-3

    other_size = pictures.detach() + 0.2 * (torch.arange(12) >= 8)[:, None, None]  # the last window
    assert trunk.shape_loss(other_size, target, torch.ones(12), window=4) < 5e-3
    other_size = pictures.detach() + 0.2 * (torch.arange(12) == 11)[:, None, None]  # one image of a window
    assert trunk.shape_loss(other_size, target, torch.ones(12)) < 5e-3
    assert trunk.shape_loss(other_size, target, torch.ones(12), window=4) > 5e-3


def test_loss_moves_the_shape_and_not_the_level(drive):
    clip = clips.make_clip(clips.Source(drive, None), clips.images_before(drive, 200, 0.5))
    target, tilt = Target.of(clip, Config()), torch.linspace(-0.1, 0.1, Config().trunk_size[0])[:, None]
    pictures = (ground_picture(clip) + tilt).expand(12, -1, -1).clone().requires_grad_(True)
    loss = trunk.shape_loss(pictures, target, torch.ones(12))
    loss.backward()
    assert loss > 0.01 and pictures.grad.abs().sum() > 0.1
    assert pictures.grad.sum().abs() < 1e-3 * pictures.grad.abs().sum()


def test_files_have_the_names_of_the_release(tmp_path):
    correction = LocalCorrection().requires_grad_(True)
    file, frozen = tmp_path / "weights" / "a.pt", torch.nn.Linear(2, 2).requires_grad_(False)
    save_weights(file, local_correction=correction, path_ruler=frozen)
    names = torch.load(file, weights_only=True)
    assert set(names) == {f"local_correction.{name}" for name in correction.state_dict()}


# ------------------------------------------------------------------------------------------------ memory


def test_true_sizes_of_both_grounds(drive):
    clip = clips.make_clip(clips.Source(drive, None), np.array([100]))
    picture = enlarged(ground_picture(clip)[None])[0].numpy() - 1.5
    assert memory.true_size_seen(drive, 100, picture) == pytest.approx(1.5, abs=2e-3)
    assert memory.true_size_carries(drive, 100, picture) == pytest.approx(1.5 - np.log(1 - SINKING), abs=5e-3)
    assert np.isnan(memory.true_size_carries(drive, 259, picture))  # nothing comes after the last image


def test_faults_change_the_own_path_only(drive):
    wrong = memory.with_faults(drive, seed=3)
    ratio = np.diff(wrong.distance) / np.diff(drive.distance)
    assert ((ratio > 1.09) | (ratio < 0.91)).any() and np.isclose(ratio, 1).any()
    assert np.isclose(wrong.true_distance, drive.true_distance).all()
    assert not np.allclose(wrong.attitude, drive.attitude)


def recording(rng: np.random.Generator, n: int = 40) -> memory.Recording:
    """A drive on which the size stays the same. The path knows it well, the plane badly."""
    size = float(rng.normal(0, 0.3))

    def noisy(spread: float, *shape: int) -> torch.Tensor:
        return torch.from_numpy(rng.normal(size, spread, (n, *shape)).astype(np.float32))

    back, links = torch.arange(n)[:, None], torch.tensor(Config().links)
    ones, known = torch.ones(n), torch.where(back >= links, 0.0, torch.nan)
    contact = torch.where((torch.arange(14) >= 1) & (torch.arange(14) <= back), noisy(0.1, 14), torch.nan)
    count = torch.isfinite(contact).float() * 4
    errors = dict(path_log_error=-4 * ones, plane_log_spread=-2 * ones, turn=0 * ones, sharpness=0 * ones)
    readings = memory.Readings(
        level=noisy(0.1), path=noisy(0.01), plane=noisy(0.1), path_found=ones, plane_found=ones, links=known,
        link_spread=0 * known + 0.01, contact=contact, contact_count=count, **errors,
    )  # fmt: skip
    return memory.Recording(readings, size * ones, size * ones)


def test_filter_learns():
    rng = np.random.default_rng(0)
    recordings = [recording(rng) for _ in range(8)]
    judge, before, after = memory.draw_batch(recordings, rng), SizeFilter(), memory.fit(recordings, seed=0, updates=30)
    with torch.no_grad():
        losses = [memory.filter_loss(memory.run_filter(one, judge.readings), judge)[0] for one in (before, after)]
    assert losses[1] < losses[0] - 0.01


def test_disturbed_recording_keeps_the_seen_ground():
    rng = np.random.default_rng(1)
    piece = recording(rng, 60)
    for _ in range(20):
        other = memory.disturbed(piece, rng)
        assert torch.equal(other.true_seen, piece.true_seen) and len(other) == 60
        assert (other.true_carries >= piece.true_carries).all()  # the ground can only be softer
        assert torch.equal(other.readings.links.nan_to_num(9), piece.readings.links.nan_to_num(9))
