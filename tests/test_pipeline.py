"""Tests of a whole run without weights: a drive is drawn, a model that knows the ground takes the place of TreadMap,
its results are written, and scripts/evaluate.py judges them."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_metrics import HEIGHT, ORIGIN_HEIGHT, SINKING, WIDTH, camera_pose, ground_depth, write_drive

from treadmap import Drive, motion
from treadmap.pipeline import run_drive

GAP = np.log((camera_pose()[2, 3] + ORIGIN_HEIGHT) / (camera_pose()[2, 3] + ORIGIN_HEIGHT - SINKING))


class LevelGround:
    """Draws level ground and keeps what it was given."""

    def __init__(self) -> None:
        self.calls, self.resets = [], 0
        self.depth = torch.from_numpy(np.where(ground_depth() > 0, ground_depth(), 60).astype(np.float32))

    def reset(self) -> None:
        self.calls, self.resets = [], self.resets + 1

    def step(self, image, K, R, C, up, height, touched, signals) -> SimpleNamespace:
        self.calls.append(dict(image=image, K=K, R=R, C=C, up=up, height=height, touched=touched, signals=signals))
        return SimpleNamespace(depth_seen=self.depth, size=0.5, gap=GAP, expected_error=(0.02, 0.03), share=0.35)


def script(name: str):
    """A file of the folder scripts as a module."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> tuple[Path, Path]:
    """A drawn drive of 26 m and the folder for its result."""
    folder = tmp_path_factory.mktemp("run")
    return write_drive(folder / "level.npz"), folder / "results"


def ready(file: Path) -> Drive:
    drive = Drive.load(file)
    return motion.prepare(drive, np.zeros((len(drive), 2)))  # it drives straight ahead


def test_every_key_image_goes_in_with_its_own_past(files):
    model, drive = LevelGround(), ready(files[0])
    result = run_drive(model, drive)
    assert model.resets == 1 and len(model.calls) == len(result.keys) == len(motion.key_images(drive))
    np.testing.assert_allclose([call["C"][0] for call in model.calls], 0.2 + drive.distance[result.keys])
    assert all(call["image"].shape == (HEIGHT, WIDTH, 3) for call in model.calls)
    assert all(call["height"] == pytest.approx(1.0) for call in model.calls)
    assert len(model.calls[0]["touched"][0]) == 0 and len(model.calls[-1]["touched"][0]) == 96
    for t, call in enumerate(model.calls):
        back, _, log_depth = call["touched"]
        assert (back <= t).all() and (back <= 13).all()
        place = drive.distance[result.keys[t - back]] + 0.2 + np.exp(log_depth)  # nearly, the camera looks down
        assert (place < drive.distance[result.keys[t]] + 0.2).all()  # the wheels have been there


def test_the_first_images_do_not_need_the_others(files):
    drive = ready(files[0])
    whole, part = LevelGround(), LevelGround()
    run_drive(whole, drive)
    run_drive(part, drive, motion.key_images(drive)[:12])
    assert len(part.calls) == 12
    for a, b in zip(whole.calls, part.calls):
        np.testing.assert_array_equal(np.concatenate(a["touched"][1:], None), np.concatenate(b["touched"][1:], None))
        np.testing.assert_array_equal(a["signals"], b["signals"])


def test_the_results_are_judged(files):
    drive_file, folder = files
    result = run_drive(LevelGround(), ready(drive_file))
    np.testing.assert_allclose(result.depth_carries(20)[250], ground_depth(sinking=0)[250], rtol=2e-3)
    saved = result.save(folder)
    assert saved == folder / "level.npz" and [file.name for file in folder.iterdir()] == ["level.npz"]
    with np.load(saved) as file:
        assert file["D"].dtype == np.float16 and file["D"].shape == (len(result.keys), HEIGHT, WIDTH)
        np.testing.assert_allclose(np.exp([file["eS"][0], file["eC"][0]]), [0.02, 0.03], rtol=1e-6)

    values = script("evaluate").judge_drive(drive_file, saved, every=1, whole_route=True)
    assert len(values["seen"][0]) == len(result.keys) - 8
    for measure, limit in dict(seen=0.1, carries=0.5, shape=0.1, size=0.1, map=0.1).items():  # cm and %
        assert values[measure][0].max() < limit, measure
    assert values["within_10cm"][0].min() == 100


def test_a_trial_does_not_take_the_place_of_the_whole_drive(files, tmp_path, monkeypatch, capsys):
    pytest.importorskip("pi3")
    run, images = script("run"), len(motion.key_images(ready(files[0])))
    monkeypatch.setattr(run, "TreadMap", SimpleNamespace(from_pretrained=lambda *arguments: LevelGround()))
    for trial, name, expected in ((["--first", "5"], "level_first5", 5), ([], "level", images)):
        monkeypatch.setattr(sys, "argv", ["run.py", str(files[0]), "--output", str(tmp_path), *trial])
        run.main()
        assert len(np.load(tmp_path / f"{name}.npz")["keys"]) == expected
    run.main()  # once more, now it is there
    assert "already there" in capsys.readouterr().out
