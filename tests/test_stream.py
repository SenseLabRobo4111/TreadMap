"""Tests of the rulers, the memory of the size, the local correction and the stream.

Most of them need no weights and run on the processor: a drawn ground with a known size, wheels that slip, and the
complete stream with a tiny trunk. The last test repeats real drives or their first images and compares the result
with the research code. It needs two folders and is skipped without them:
weights/  treadmap.safetensors and Pi3X/ with the released weights of Pi3X
golden/   one .npz file for each drive with the arguments of TreadMap.step and its results, see golden_step()
The limits are strict on the same kind of card with the same version of PyTorch, and wide otherwise, see rounds_alike().
"""

import math
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from treadmap.config import Config
from treadmap.local import LocalCorrection
from treadmap.memory import Readings, SizeFilter, SizeMemory, link
from treadmap.rulers import Lens, PathRuler, StandingPlane, View, read_contacts

WEIGHTS, GOLDEN = Path("weights"), Path("golden")  # seen from the folder in which pytest is started
LENS = torch.tensor([[250.0, 0, 256], [0, 250.0, 140], [0, 0, 1]])
HEIGHT = 1.2  # metres
torch.manual_seed(0)


# ------------------------------------------------------------------------------------------------ rulers


def flat_view(pitch: float = 0.0, images: int = 6) -> tuple[View, torch.Tensor]:
    """A camera that has driven over flat ground with a random pattern, and the true log depth of its picture.

    pitch: error of the attitude of the new camera, degrees.
    """
    c, lens = Config(), Lens(LENS, (320, 512))
    s, k = math.sin(0.2), math.cos(0.2)
    down = torch.tensor([[1.0, 0, 0], [0, k, s], [0, -s, k]])  # camera axes -> x right, y down, z ahead
    rays = lens.grid(*c.feature_size)[1] @ down.T
    depth = torch.where(rays[..., 1] > 0.05, HEIGHT / rays[..., 1].clamp(min=0.05), 20 * HEIGHT)
    noise = torch.randn(1, c.feature_channels, 160, 160, generator=torch.Generator().manual_seed(1))

    def features(ahead: float) -> torch.Tensor:
        """The pattern of the ground (20 x 20 m) as a camera sees it that has driven so far."""
        ground = depth[..., None] * rays + torch.tensor([0, 0, ahead])
        at = torch.stack([ground[..., 0] / 10, ground[..., 2] / 10 - 0.9], -1)
        seen = F.grid_sample(noise, at[None], align_corners=False)[0]
        return F.normalize(seen * (depth < 10) + 0.2 * noise[0, :, :1, :1], dim=0)

    way = torch.tensor([0.6 * (i + 1) for i in range(images)])
    s, k = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    wrong = torch.tensor([[1.0, 0, 0], [0, k, -s], [0, s, k]])
    view = View(
        lens=lens,
        up=-down[1],
        height=HEIGHT,
        features=features(4.0),
        context=torch.zeros(c.feature_channels, *c.feature_size),
        earlier=torch.stack([features(4.0 - float(w)) for w in way]),
        turn=wrong.expand(images, 3, 3),
        way=torch.stack([down.T @ torch.tensor([0, 0, float(w)]) for w in way]),
        steps=torch.arange(1, images + 1),
    )
    return view, torch.log(depth)


def plain_ruler() -> PathRuler:
    """A path ruler that has learned nothing: every place counts alike and the curves are simply added."""
    ruler = PathRuler()
    nn.init.zeros_(ruler.weigh.weight)
    nn.init.zeros_(ruler.weigh.bias)
    return ruler.requires_grad_(False)


def test_lens_projects_its_grid_onto_itself():
    lens = Lens(LENS, (320, 512))
    places, points = lens.grid(20, 32)
    projected, seen = lens.project(points * 5)
    assert torch.allclose(projected, places, atol=1e-5) and seen.all()
    assert not lens.project(-points)[1].any()


@pytest.mark.parametrize("wrong", [-0.3, 0.0, 0.2])
def test_path_ruler_finds_the_size(wrong):
    view, depth = flat_view()
    reading = plain_ruler()(view, depth - wrong)
    assert reading.found and abs(float(reading.size) - wrong) < 0.02
    assert reading.tilts.abs().max() < np.radians(0.05)


@pytest.mark.parametrize("pitch", [-0.2, 0.2])
def test_path_ruler_takes_out_a_wrong_pitch(pitch):
    view, depth = flat_view(pitch)
    reading = plain_ruler()(view, depth)
    assert abs(float(reading.size)) < 0.02
    assert torch.allclose(reading.tilts[:3].rad2deg(), torch.tensor(-pitch), atol=0.1)  # the three nearest images


def test_path_ruler_needs_two_images():
    view, depth = flat_view(images=1)
    reading = plain_ruler()(view, depth)
    assert not reading.found and reading.size == 0


def test_standing_plane_reads_the_near_ground():
    view, _ = flat_view()
    plane = StandingPlane(view.lens, view.up, HEIGHT, Config())
    far = plane.distance > np.log(5.5 * HEIGHT)
    reading = plane.read(plane.distance - 0.1 + 0.5 * far)
    assert reading.found and abs(float(reading.size) - 0.1) < 1e-5
    assert abs(float(plane.mean(plane.guess - plane.distance))) < 1e-6


def test_contacts_are_read_in_the_right_image():
    pictures = [torch.full((322, 518), 1.0), torch.full((322, 518), 2.0), torch.full((322, 518), 3.0)]
    back = np.array([1, 1, 1, 3, 3, 2, 9, 9])  # one place is not enough, and there is no image 9
    at = np.random.default_rng(0).uniform(-0.8, 0.8, (8, 2)).astype(np.float32)
    log_distance = np.array([1.1, 1.2, 1.9, 3.4, 3.6, 2, 2, 2], np.float32)
    size, count = read_contacts((back, at, log_distance), pictures, Config())
    assert count.tolist() == [0, 3, 0, 2] + [0] * 10
    assert torch.isfinite(size).tolist() == [False, True, False, True] + [False] * 10
    np.testing.assert_allclose(size[[1, 3]], [0.2, 0.5], atol=1e-5)


# -------------------------------------------------------------------------------- memory and local correction


def readings(path: float, others: float, links: int) -> Readings:
    """One image: the path says one size, the plane and the touched places another one. links: images so far."""

    def one(x: float) -> torch.Tensor:
        return torch.tensor([float(x)])

    counts = torch.where(torch.arange(14) <= links, 8.0, 0.0)[None] * (torch.arange(14) > 0)
    known = torch.tensor([[0.0 if j <= links else torch.nan for j in Config().links]])
    return Readings(
        level=one(others),
        path=one(path),
        path_log_error=one(-3.5),
        path_found=one(1),
        plane=one(others),
        plane_log_spread=one(-3),
        plane_found=one(1),
        links=known,
        link_spread=torch.where(torch.isfinite(known), 0.01, torch.nan),
        contact=torch.where(counts > 0, others, torch.nan),
        contact_count=counts,
        turn=one(0),
        sharpness=one(0),
    )


@torch.no_grad()
def test_filter_holds_the_size_when_the_wheels_slip():
    memory = SizeMemory()
    for t in range(30):
        size, carries, error, _ = memory(readings(0.5, 0.5, t))[0].tolist()
    assert abs(size - 0.5) < 0.02 and 0 <= carries - size < 0.05
    assert error < -3
    slip = [memory(readings(0.5 + np.log(1.6), 0.5, 30))[0, 0].item() for _ in range(5)]
    assert max(slip) - size < 0.1 * np.log(1.6)
    assert all(len(one.past) == 13 for one in memory.filters)


@torch.no_grad()
def test_filter_takes_its_constant_off_the_path_ruler():
    plain, other = SizeFilter(), SizeFilter()
    other.path_offset += 0.05
    for t in range(20):
        assert torch.allclose(other(readings(0.55, 0.52, t)), plain(readings(0.5, 0.52, t)), atol=1e-6)


@torch.no_grad()
def test_gap_stays_while_the_rulers_are_silent():
    one, nothing = SizeFilter(), torch.zeros(1)
    for t in range(30):
        size, carries = one(readings(0.5, 0.6, t))[0, :2].tolist()
    assert carries - size == pytest.approx(0.1, abs=0.01)
    for t in range(30, 80):
        silent = dict(path_found=nothing, plane_found=nothing, contact_count=torch.zeros(1, 14))
        later = one(replace(readings(0.5, 0.6, t), **silent))[0, :2].tolist()
    assert later == pytest.approx([size, carries], abs=1e-3)


@torch.no_grad()
def test_filter_works_on_several_drives_at_once():
    one, both = SizeFilter(), SizeFilter()
    for t in range(8):
        a, b = readings(0.5, 0.45, t), readings(-0.2, 0.1, t)
        single = one(a)
        pair = both(Readings(**{k: torch.cat([v, vars(b)[k]]) for k, v in vars(a).items()}))
    assert torch.allclose(pair[0], single[0], atol=1e-6)


@torch.no_grad()
def test_expected_error_stays_limited_when_all_rulers_are_silent():
    memory, nothing = SizeMemory(), torch.zeros(1)
    for t in range(80):
        now = replace(readings(0.5, 0.5, t), path_found=nothing, plane_found=nothing, contact_count=torch.zeros(1, 14))
        now.link_spread = torch.where(torch.isfinite(now.links), 0.3, torch.nan)  # the pictures hardly agree
        _, _, error, _ = memory(now)[0].tolist()
    assert np.log(0.3) < error <= 0.5 * np.log(0.1) + 1e-6


def test_link_is_the_middle_difference_on_the_ground():
    now = torch.randn(322, 518)
    ground = torch.arange(23)[:, None].expand(23, 37) > 10
    then = now + 0.07
    then[:140] += 5  # no ground there
    middle, scatter = link(then, now, ground, 4)
    assert abs(float(middle) - 0.07) < 1e-5 and scatter < 1e-5


@torch.no_grad()
def test_local_correction_starts_without_effect():
    view, depth = flat_view()
    correction = LocalCorrection()
    assert correction(view, depth, torch.zeros(6)).abs().max() == 0
    finer = F.avg_pool2d(depth[None], 2)[0]
    same, often = correction.compare(view, finer, torch.zeros(6))
    near = (often[0, 8] > 0.99) & (finer.exp().reshape(-1) < 5)  # seen by all near images, on the pattern
    assert near.sum() > 1000
    best = same[0, :, near].argmax(0)
    assert ((best - 8).abs() <= 1).float().mean() > 0.95  # the agreement peaks at the true size, 8 of 0 to 16


# ------------------------------------------------------------------------------------- stream with a tiny trunk

SMALL = replace(
    Config(),
    image_size=(80, 128),
    trunk_size=(84, 126),
    feature_size=(40, 64),
    field_size=(10, 16),
    rounds=((0, 200), (1, 400), (1, 400)),
    places_min=50,
    ground_min=10,
    link_every=2,
)


class TinyEncoder(nn.Module):
    """Takes the place of the image encoder."""

    def __init__(self, width: int):
        super().__init__()
        self.patch = nn.Conv2d(3, width, 14, 14)

    def forward(self, x, is_training):
        return {"x_norm_patchtokens": self.patch(x).flatten(2).transpose(1, 2)}


def tiny_stream():
    """The complete method with a trunk of 32 channels and random weights."""
    pytest.importorskip("pi3")
    from pi3.models.dinov2.layers import Mlp, PatchEmbed
    from pi3.models.layers.attention import FlashAttentionRope
    from pi3.models.layers.block import BlockRope, PoseInjectBlock
    from pi3.models.layers.conv_head import ConvHead
    from pi3.models.layers.pos_embed import RoPE2D
    from pi3.models.layers.transformer_head import TransformerDecoder

    from treadmap.network import GroundWeights, TwoPartTrunk
    from treadmap.stream import TreadMap

    torch.manual_seed(0)
    width, heads, rope = 32, 2, RoPE2D(freq=100)
    common = dict(dim=width, num_heads=heads, qkv_bias=True, init_values=0.01, qk_norm=True, ffn_layer=Mlp)
    common["norm_layer"] = partial(nn.LayerNorm, eps=1e-6)
    pi3x = SimpleNamespace(
        encoder=TinyEncoder(width),
        ray_embed=PatchEmbed(img_size=224, patch_size=14, in_chans=2, embed_dim=width),
        register_token=nn.Parameter(torch.randn(1, 1, 5, width)),
        decoder=nn.ModuleList([BlockRope(attn_class=FlashAttentionRope, rope=rope, **common) for _ in range(36)]),
        pose_inject_blk=nn.ModuleList([PoseInjectBlock(**common) for _ in range(5)]),
        point_decoder=TransformerDecoder(2 * width, width, width, depth=1, dec_num_heads=heads, rope=rope),
        point_head=ConvHead(4, width, [2, 1], dim_proj=width, dim_upsample=[32, 32, 32], projects=nn.Identity()),
        image_mean=torch.full((1, 3, 1, 1), 0.45),
        image_std=torch.full((1, 3, 1, 1), 0.22),
    )
    trunk = TwoPartTrunk(pi3x, SMALL)
    change = {k: 0.1 * torch.randn_like(v) for k, v in trunk.named_parameters() if k.startswith("point_decoder")}
    trunk.ground_weights = GroundWeights(trunk, change, F.normalize(torch.randn(10, 2 * width), dim=1), SMALL)
    return TreadMap(trunk, PathRuler(SMALL), SizeMemory(SMALL), LocalCorrection(SMALL), SMALL)


def drive(model, images: int, array=np.asarray) -> list:
    """Drives straight ahead with random images, places 1 m ahead are touched two images later. array: kind of input."""
    noise = np.random.default_rng(0)
    K = np.array([[60.0, 0, 64], [0, 60.0, 40], [0, 0, 1]])
    up = np.array([0, -np.cos(0.2), -np.sin(0.2)])
    out = []
    for t in range(images):
        n = 6 if t > 1 else 0
        touched = (np.full(n, 2), noise.uniform(-0.5, 0.5, (n, 2)).astype(np.float32), np.zeros(n, np.float32))
        image = noise.integers(0, 256, (80, 128, 3), dtype=np.uint8)
        C = np.array([5e5, 4e6, 0.5 * t])  # far from the origin, as satellite coordinates are
        image, lens, R, C, upward, signals = map(array, (image, K, np.eye(3), C, up, np.array([0.1, 0, 0, 0.2])))
        out.append(model.step(image, lens, R, C, upward, HEIGHT, tuple(map(array, touched)), signals))
    return out


def test_stream_keeps_a_fixed_number_of_images():
    model = tiny_stream()
    first = drive(model, 28)
    memory = model.trunk.memory
    assert len(model.path.images) == 26 and len(memory.tokens) == 8
    assert {len(kept) for kept in memory.keys_values.values()} == {12}
    assert all(len(one.past) == 13 for one in model.size_memory.filters)
    ground = first[-1]
    assert ground.depth_seen.shape == ground.depth_carries.shape == (80, 128)
    assert torch.isfinite(ground.depth_seen).all() and ground.expected_error[0] > 0
    assert torch.allclose(ground.depth_carries, (ground.depth_seen * np.exp(ground.gap)).clamp(max=500))
    assert 0.35 <= ground.share <= 1
    assert abs(model.path.images[-1].driven - 13.5) < 1e-3

    model.reset()
    again = drive(model, 5, array=torch.from_numpy)
    for a, b in zip(first, again):
        assert torch.equal(a.depth_seen, b.depth_seen) and a.size == b.size and a.share == b.share


def test_images_come_as_bytes_or_as_numbers():
    pytest.importorskip("pi3")
    from treadmap.stream import as_image

    image = np.random.default_rng(0).integers(0, 256, (80, 128, 3), dtype=np.uint8)
    numbers = image.transpose(2, 0, 1) / 255  # 64 bits, as numpy makes them
    expected = torch.from_numpy(image).permute(2, 0, 1).float() / 255
    for given in (image, torch.from_numpy(image), numbers, numbers.astype(np.float16), torch.from_numpy(numbers)):
        got = as_image(given, torch.device("cpu"), SMALL)
        assert got.dtype == torch.float32 and torch.allclose(got, expected, atol=1e-3)


def test_wrong_image_size_is_refused():
    model = tiny_stream()
    with pytest.raises(ValueError, match="rows"):
        model.step(np.zeros((40, 64, 3), np.uint8), LENS, np.eye(3), np.zeros(3), [0, -1, 0], 1.0, ([], [], []), [0, 0])


# ------------------------------------------------------------------------------------------- recorded values


def golden_step(file, t: int) -> tuple:
    """Arguments of TreadMap.step for image t. touched_start gives the first touched place of every image."""
    part = slice(file["touched_start"][t], file["touched_start"][t + 1])
    touched = tuple(file[k][part] for k in ("touched_back", "touched_place", "touched_log_distance"))
    return (file["image"][t], file["K"], *(file[k][t] for k in ("R", "C", "up", "height")), touched, file["signals"][t])


def rounds_alike(recorded) -> bool:
    """Whether a file was recorded on the same kind of card and with the same version of PyTorch.

    The trunk computes with 16 bits, and every other card or version rounds in its own way.
    """
    if "torch" not in recorded:
        return False
    return str(recorded["card"]) == torch.cuda.get_device_name() and str(recorded["torch"]) == torch.__version__


@pytest.mark.parametrize("path", sorted(GOLDEN.glob("*.npz")) or [None], ids=lambda p: p.stem if p else "none")
def test_same_as_the_research_code(path):
    if path is None or not (WEIGHTS / "treadmap.safetensors").exists() or not torch.cuda.is_available():
        pytest.skip("needs golden/, weights/ and a graphics card")
    from treadmap import TreadMap

    model = TreadMap.from_pretrained(WEIGHTS, WEIGHTS / "Pi3X")
    with np.load(path) as file:
        file = dict(file)
    strict = rounds_alike(file)
    depth_limit, size_limit, share_limit = (1e-3, 1e-3, 1e-6) if strict else (1e-2, 1e-2, 0.05)
    for t in range(len(file["image"])):
        ground = model.step(*golden_step(file, t))
        depth = ground.depth_seen.half().float().cpu().numpy()
        off = np.abs(depth / file["depth_seen"][t].astype(np.float32) - 1)
        assert (off.max() if strict else np.median(off)) < depth_limit, f"depth of image {t}"
        assert abs(ground.size - file["size"][t]) < size_limit, f"size of image {t}"
        assert abs(ground.gap - file["gap"][t]) < size_limit, f"gap of image {t}"
        assert abs(ground.share - file["share"][t]) < share_limit, f"share of image {t}"
        if strict:
            np.testing.assert_allclose(np.log(ground.expected_error), file["log_expected_error"][t], atol=1e-3)
