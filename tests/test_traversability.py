"""Tests of the traversability head.

Most of them need no weights and run on the processor. The last one compares the head with the research code. It needs
weights/treadmap.safetensors and golden/head.npz (seven images of a FoMo drive, their depth maps, and the log odds that
the research code gives for them) and is skipped without them.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from safetensors import safe_open

from treadmap import traversability as tr

WEIGHTS, GOLDEN = Path("weights/treadmap.safetensors"), Path("golden/head.npz")
CPU = torch.device("cpu")
K = torch.tensor([[200.0, 0, 256], [0, 200.0, 160], [0, 0, 1]])
torch.manual_seed(0)


def feet(vehicle: tr.VehicleSize = tr.WARTHOG) -> tuple[tr.Ways, tr.Footprints]:
    ways = tr.arcs(vehicle)
    return ways, tr.Footprints(vehicle, ways, CPU)


def camera(height: float, down: float) -> np.ndarray:
    """From the axes of a camera to level axes. It looks ahead and down by some degrees."""
    s, c = math.sin(math.radians(down)), math.cos(math.radians(down))
    pose = np.eye(4)
    pose[:3, :3] = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
    pose[2, 3] = height
    return pose


def ground_depth(pose: np.ndarray, height_of) -> torch.Tensor:
    """Depth map (320 x 512) of a ground whose height is a function of x and y, found along every ray."""
    v, u = np.mgrid[0:320, 0:512] + 0.5
    rays = np.stack([(u - 256) / 200, (v - 160) / 200, np.ones(u.shape)], -1) @ pose[:3, :3].T
    depth = np.full(u.shape, 40.0)
    for z in np.arange(30, 0.3, -0.01):  # the nearest place where the ray is under the ground
        point = rays * z + pose[:3, 3]
        depth = np.where(point[..., 2] < height_of(point[..., 0], point[..., 1]), z, depth)
    return torch.tensor(depth, dtype=torch.float32)


def test_slopes_are_exact():
    x, y = tr.cell_middles(CPU)
    ways, footprints = feet()
    values = footprints.worst_values(math.tan(math.radians(10)) * x)[6]  # straight ahead, uphill
    assert values[:, 1].allclose(torch.tensor(0.5), atol=1e-3)
    assert values[:, 0].abs().max() < 1e-3
    assert values[:, 2:].abs().max() < 0.25
    values = footprints.worst_values(math.tan(math.radians(8)) * y)[6]  # leaning to the right
    assert values[:, 0].allclose(torch.tensor(0.4), atol=1e-3)
    assert ways.x.shape == (13, 33)


def test_a_box_blocks_the_ways_that_meet_it():
    x, y = tr.cell_middles(CPU)
    box = 0.4 * ((x - 6).abs() < 0.25) * (y.abs() < 0.25)
    ways, footprints = feet()
    blocked = footprints.worst_values(box).amax(-1) > 1
    assert blocked[6].any() and not blocked[0].any() and not blocked[12].any()
    front = ways.distance + tr.WARTHOG.length / 2
    assert abs(front[blocked[6].int().argmax()] - 5.8) < 0.25  # the front of the vehicle has reached the box


def test_any_way_can_be_given():
    ways = tr.Ways(np.full((1, 4), 5.0), np.linspace(-1, 1, 4)[None], np.full((1, 4), math.pi / 2), np.arange(4) * 0.5)
    x, _ = tr.cell_middles(CPU)
    values = tr.Footprints(tr.SCOUT, ways, CPU).worst_values(math.tan(math.radians(10)) * x)
    assert values[..., 0].allclose(torch.tensor(0.5), atol=1e-3)  # across the slope, so it rolls
    assert values[..., 1].abs().max() < 1e-3


def test_level_map_of_a_bump():
    """The depth map of flat ground with a bump gives back its heights."""
    pose = camera(1.0, 15)
    depth = ground_depth(pose, lambda x, y: 0.3 * np.exp(-((x - 5) ** 2 + (y - 1) ** 2) / 0.5))
    log_depth = torch.nn.functional.avg_pool2d(depth.log()[None, None], 2)[0, 0]
    kept = tr.Kept(log_depth, torch.zeros(3, *tr.HALF), pose, 0.0)
    level = tr.draw_level_map([kept], K, pose, 1.0)
    x, y = tr.cell_middles(CPU)
    true = 0.3 * torch.exp(-((x - 5) ** 2 + (y - 1) ** 2) / 0.5)
    near = torch.isfinite(level.middle) & (x < 4.6)  # in front of the bump, nothing is hidden
    assert near.sum() > 300
    assert (level.middle - true)[near].abs().median() < 0.01
    assert level.middle[19, 28] > 0.2  # the bump itself
    assert torch.isfinite(level.filled).all()


def test_the_memory_takes_every_third_image():
    head = tr.TraversabilityHead(1)
    image, depth = torch.zeros(3, *tr.IMAGE, dtype=torch.uint8), torch.full(tr.IMAGE, 5.0)
    for i in range(30):
        pose = np.eye(4)
        pose[0, 3] = 0.5 * i
        head.keep(image, depth, pose)
    driven = [q.driven for q in head.past()]
    assert driven == pytest.approx([5.5, 7, 8.5, 10, 11.5, 13, 14.5])


def test_the_head_runs_without_trained_weights():
    head, pose = tr.TraversabilityHead(2).eval(), camera(1.0, 15)
    image = torch.randint(0, 255, (3, *tr.IMAGE), dtype=torch.uint8)
    head.keep(image, ground_depth(pose, lambda x, y: 0 * x), pose)
    for vehicle in (tr.WARTHOG, tr.SCOUT_MINI):
        out = head(image, torch.randn(23, 37, 1024), K, pose, 1.0, vehicle, tr.arcs(vehicle))
        assert out.log_odds.shape == out.seen.shape and out.log_odds.shape[0] == 13
        assert torch.isfinite(out.log_odds).all() and len(out.front) == out.log_odds.shape[1]
        assert out.cost.shape == (13,) and out.free_distance().shape == (13,)


def test_blocked_places_end_a_way():
    odds, seen = torch.full((2, 5), -3.0), torch.ones(2, 5)
    odds[0, 3], odds[1, 1], seen[1, 1] = 2.0, 2.0, 0.5  # the second one lies where the camera has not looked
    out = tr.Traversability(odds, seen, np.arange(5) + 3.0)
    assert out.free_distance().tolist() == [6.0, tr.LAST]
    assert out.cost.tolist() == [2.0, -3.0]


@pytest.mark.skipif(not (WEIGHTS.exists() and GOLDEN.exists()), reason="needs weights/ and golden/head.npz")
def test_head_as_in_the_research_code():
    head = tr.TraversabilityHead()
    with safe_open(WEIGHTS, "pt") as file:
        names = [name for name in file.keys() if name.startswith("traversability.")]
        head.load_state_dict({name.removeprefix("traversability."): file.get_tensor(name) for name in names})
    data = np.load(GOLDEN)
    ends, K = np.r_[0, np.cumsum(data["jpeg_size"])], torch.tensor(data["K"], dtype=torch.float32)
    for i, log_depth in enumerate(data["log_depth"]):
        image = cv2.imdecode(data["jpeg"][ends[i] : ends[i + 1]], cv2.IMREAD_COLOR)[..., ::-1].copy()
        image = torch.from_numpy(image).permute(2, 0, 1)
        kept = tr.Kept(
            torch.from_numpy(log_depth).float(), tr.look(image), data["cameras"][i], float(data["driven"][i])
        )
        head.kept.extend([kept] * tr.EVERY)  # as if the images between them were there
    patches = torch.from_numpy(data["patches"]).float()
    for name in ("warthog", "scout_mini"):
        vehicle = getattr(tr, name.upper())
        out = head(image, patches, K, data["level"], float(data["height"]), vehicle, tr.arcs(vehicle))
        difference = (out.log_odds - torch.from_numpy(data[f"log_odds_{name}"])).abs()
        assert difference.median() < 0.01 and difference.max() < 0.3
