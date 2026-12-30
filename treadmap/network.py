"""The trunk: layers of Pi3X in two parts.

First part, 21 layers. Every image passes them once. It looks at itself and at the keys and values that
the last 11 images have left in the memory. Nothing in the memory is computed again.
Second part, 15 layers. The newest eight images look at each other, so that they agree on one scene.

The trunk returns pictures: maps of the log depth in the unit of the trunk. Their size in metres is still
open. The rulers and the memory of the size find it.

On a graphics card, the trunk computes with 16 bits (bfloat16), as for all our results. On the processor it
computes with 32 bits, which gives slightly other numbers.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F
from pi3.models.layers.prope import _prepare_apply_fns
from torch import Tensor, nn

from .config import Config

REGISTERS = 5  # tokens of every image that belong to no patch


def attend(attention: nn.Module, x: Tensor, gather: Callable, positions: Tensor | None, poses: tuple | None) -> Tensor:
    """Attention of the tokens x (images, tokens, width) over several images.

    gather: joins the queries, keys and values of x with those of the other images.
    positions: rows and columns of the tokens. poses: functions of Layers.pose_functions. One of the two is given.
    """
    images, tokens, width = x.shape
    parts = attention.qkv(x).reshape(images, tokens, 3, attention.num_heads, width // attention.num_heads)
    q, k, v = parts.permute(2, 0, 3, 1, 4)
    q, k = attention.q_norm(q).to(v.dtype), attention.k_norm(k).to(v.dtype)
    if positions is not None:
        q, k = attention.rope(q, positions), attention.rope(k, positions)
    q, k, v = gather(q, k, v)
    if poses is not None:
        into_queries, into_memory, out_of_result = poses
        q, k, v = into_queries(q), into_memory(k), into_memory(v)
    result = F.scaled_dot_product_attention(q, k, v)
    if poses is not None:
        result = out_of_result(result)
    return attention.proj(result.transpose(1, 2).reshape(images, tokens, width))


def join_window(windows: int, images: int) -> Callable:
    """Function gather of attend for windows in which all images look at each other."""

    def join(x: Tensor) -> Tensor:
        heads, tokens, width = x.shape[1:]
        x = x.reshape(windows, images, heads, tokens, width).transpose(1, 2)
        return x.reshape(windows, heads, images * tokens, width)

    return lambda q, k, v: (join(q), join(k), join(v))


def pixel_rays(K: Tensor, config: Config) -> Tensor:
    """Directions of the pixels of the trunk image: 1, 2 (right, down), rows, columns.

    K: lens matrix (3, 3) of the input image in its pixels.
    """
    (rows, columns), (height, width) = config.trunk_size, config.image_size
    y = torch.arange(rows, device=K.device)[:, None].expand(rows, columns) + 0.5
    x = torch.arange(columns, device=K.device)[None].expand(rows, columns) + 0.5
    across, down = K[0] * (columns / width), K[1] * (rows / height)
    return torch.stack([(x - across[2]) / across[0], (y - down[2]) / down[1]])[None]


class TrunkMemory:
    """What the trunk keeps of the last images: keys and values of the first part, and the tokens after it."""

    def __init__(self, config: Config):
        self.length = config.memory_images + 1
        self.keys_values: dict[str, deque] = {}
        self.tokens: deque[Tensor] = deque(maxlen=config.window)

    def gather(self, layer: str) -> Callable:
        """Function gather of attend that stores the new image and lets it look at all images in the memory."""
        kept = self.keys_values.setdefault(layer, deque(maxlen=self.length))

        def join(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            kept.append((k, v))
            return q, torch.cat([pair[0] for pair in kept], 2), torch.cat([pair[1] for pair in kept], 2)

        return join


class GroundWeights:
    """Weights between the released state (share 0) and the state that was trained off road (share 1).

    The nearer the images come to the images of the training, the larger is the share of the trained state. The
    released file changes the layers 19 to 36, so also the last three of the first part, two pose blocks and the
    head for the depth.
    """

    def __init__(self, trunk: nn.Module, change: Mapping[str, Tensor], looks: Tensor, config: Config):
        """change: trained minus released weights by name. looks: images of the training (images, 2 * width)."""
        own = dict(trunk.named_parameters())
        device = next(trunk.parameters()).device
        self.states = [(own[name], own[name].data.half(), new.to(device).half()) for name, new in change.items()]
        self.looks = looks.to(device).bfloat16().float()  # rounded, see nearest
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Forgets the ground. The next image sets the share."""
        self.nearness: float | None = None
        self.share: float | None = None

    def nearest(self, patches: Tensor) -> float:
        """Mean cosine between the look of an image and the nearest looks of the training.

        patches: tokens of the image encoder (rows, columns, width). The look joins the mean of the upper and
        of the lower half of the picture. Looks, cosines and their mean are rounded to 16 bits (bfloat16, steps of
        1/256 near one). The constants of the share were chosen with this rounding, so it has to stay.
        """
        half = len(patches) // 2
        upper = F.normalize(patches[:half].mean((0, 1)), dim=-1)
        lower = F.normalize(patches[half:].mean((0, 1)), dim=-1)
        look = torch.cat([upper, lower]) / 2**0.5
        with torch.autocast(look.device.type, enabled=False):
            cosines = (self.looks @ look.bfloat16().float()).bfloat16()
        return float(cosines.topk(self.config.share_neighbours)[0].float().mean().bfloat16())

    def follow(self, patches: Tensor) -> None:
        """Sets the weights for the ground of the new image. patches: as in nearest."""
        c, new = self.config, self.nearest(patches)
        self.nearness = new if self.nearness is None else c.share_keep * self.nearness + (1 - c.share_keep) * new
        rise = 1 / (1 + math.exp(min((c.share_middle - self.nearness) / c.share_width, 700.0)))
        self.set(c.share_min + (1 - c.share_min) * rise)

    @torch.no_grad()
    def set(self, share: float) -> None:
        """Mixes the weights, unless the share has hardly moved since the last time."""
        if self.share is not None and abs(share - self.share) <= self.config.share_step:
            return
        for weight, released, change in self.states:
            weight.data.copy_(released.float() + share * change.float())
        self.share = share


class Layers(nn.Module):
    """The layers of the decoder of Pi3X, with the blocks that take in the relative poses."""

    def __init__(self, pi3x: nn.Module, config: Config):
        super().__init__()
        self.config = config
        self.decoder = pi3x.decoder
        self.pose_inject_blk = pi3x.pose_inject_blk
        rows, columns = config.patches
        places = torch.cartesian_prod(torch.arange(rows), torch.arange(columns)) + 1
        places = torch.cat([torch.zeros(REGISTERS, 2, dtype=places.dtype), places])
        self.register_buffer("places", places[None], persistent=False)

    def pose_functions(self, cameras: Tensor, bits: int) -> tuple:
        """Functions that write poses into queries, into keys and values, and out of the result of an attention.

        cameras: windows, images, 4, 4, from the axes of the newest camera to those of each camera.
        bits: precision with which the poses are inverted. All our results come from 32 bits in the first part and
        16 bits (bfloat16) in the second one. Other choices change the depth by 0.2 to 0.3 % on average.
        """
        rows, columns = self.config.patches
        with torch.autocast(cameras.device.type, dtype=torch.bfloat16, enabled=bits == 16):
            return _prepare_apply_fns(
                head_dim=self.pose_inject_blk[0].attn.head_dim,
                viewmats=cameras,
                Ks=None,
                patches_x=columns,
                patches_y=rows,
                image_width=self.config.trunk_size[1],
                image_height=self.config.trunk_size[0],
            )

    def forward(self, x: Tensor, which: Iterable[int], gather: Callable, poses: tuple) -> Tensor:
        """Passes the tokens x (images, tokens, width) through some of the layers.

        gather: returns the function gather of attend for the name of a layer. poses: result of pose_functions.
        """
        positions = self.places.expand(len(x), -1, -1)
        for i in which:
            block = self.decoder[i]
            if i % 2 == 0:  # here, every image looks at itself only
                x = block(x, xpos=positions)
                continue
            x = x + block.ls1(attend(block.attn, block.norm1(x), gather(f"layer {i}"), positions, None))
            x = x + block.ls2(block.mlp(block.norm2(x)))
            if i in self.config.pose_layers:
                block = self.pose_inject_blk[self.config.pose_layers.index(i)]
                p = x[:, REGISTERS:]
                seen = attend(block.attn, block.norm1(p), gather(f"poses {i}"), None, poses)
                p = p + block.ls1(seen) + block.ls2(block.mlp(block.norm2(p)))
                x = torch.cat([x[:, :REGISTERS], p], 1)
        return x


class TwoPartTrunk(nn.Module):
    """Pi3X as a trunk for a stream of images. All parts are taken over from a Pi3X network."""

    def __init__(self, pi3x: nn.Module, config: Config = Config()):
        super().__init__()
        self.config = config
        self.encoder = pi3x.encoder
        self.ray_embed = pi3x.ray_embed
        self.register_token = pi3x.register_token
        self.layers = Layers(pi3x, config)
        self.point_decoder = pi3x.point_decoder
        self.point_head = pi3x.point_head
        self.register_buffer("image_mean", pi3x.image_mean[0], persistent=False)
        self.register_buffer("image_std", pi3x.image_std[0], persistent=False)
        self.ground_weights: GroundWeights | None = None
        self.patches: Tensor | None = None  # of the newest image (patches, width), the traversability head reads them
        self.reset()

    def reset(self) -> None:
        """Forgets all images."""
        self.memory = TrunkMemory(self.config)
        if self.ground_weights is not None:
            self.ground_weights.reset()

    def encode(self, images: Tensor) -> Tensor:
        """Tokens of the patches (images, patches, width). images: images, 3, rows, columns in 0..1."""
        x = F.interpolate(images, size=self.config.trunk_size, mode="bicubic", antialias=True).clamp(0, 1)
        return self.encoder((x - self.image_mean) / self.image_std, is_training=True)["x_norm_patchtokens"]

    def first_part(self, patches: Tensor, K: Tensor, cameras: Tensor) -> Tensor:
        """Tokens of the new image after the first part (1, tokens, width). The memory takes in the image.

        patches: result of encode for this image. cameras: images in the memory and the new one (images, 4, 4).
        """
        x = patches + self.ray_embed(pixel_rays(K, self.config)).to(patches.dtype)
        x = torch.cat([self.register_token[0].to(x.dtype), x], 1)
        into_queries, _, out_of_result = self.layers.pose_functions(cameras[None, -1:], bits=32)
        poses = (into_queries, self.layers.pose_functions(cameras[None], bits=32)[1], out_of_result)
        return self.layers(x, range(self.config.first_layers), self.memory.gather, poses)

    def second_part(self, tokens: Tensor, cameras: Tensor, bits: int = 16) -> Tensor:
        """Tokens of the last two layers, one behind the other (windows, images, tokens, 2 * width).

        tokens: results of the first part (windows, images, tokens, width). cameras: windows, images, 4, 4.
        bits: see Layers.pose_functions. The weights were trained with 32.
        """
        windows, images = tokens.shape[:2]
        join, poses = join_window(windows, images), self.layers.pose_functions(cameras, bits)
        last = self.config.all_layers - 1
        x = self.layers(tokens.flatten(0, 1), range(self.config.first_layers, last), lambda layer: join, poses)
        y = self.layers(x, [last], lambda layer: join, poses)
        return torch.cat([x, y], -1).unflatten(0, (windows, images))

    def pictures(self, tokens: Tensor) -> Tensor:
        """Log depth in the unit of the trunk (images, rows, columns). tokens: some images of second_part."""
        rows, columns = self.config.patches
        x = self.point_decoder(tokens, xpos=self.layers.places.expand(len(tokens), -1, -1))
        with torch.autocast(x.device.type, enabled=False):
            depth = self.point_head(x[:, REGISTERS:].float(), patch_h=rows, patch_w=columns)[1]
        return depth[:, 0].clamp(max=self.config.max_log_depth)

    def forward(self, image: Tensor, K: Tensor, cameras: Tensor, back: Sequence[int]) -> Tensor:
        """Pictures of the new image and of earlier ones, all from the same window (len(back), rows, columns).

        image: 3, rows, columns in 0..1. K: lens matrix of this image in its pixels (3, 3).
        cameras: from the axes of the new camera to those of each camera in the memory (images, 4, 4), the new
        one last, lengths in the unit of the trunk. back: how many images back each picture lies, 0 = new.
        """
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=image.is_cuda):
            patches = self.encode(image[None])
            self.patches = patches[0]
            if self.ground_weights is not None:
                self.ground_weights.follow(patches[0].float().unflatten(0, self.config.patches))
            self.memory.tokens.append(self.first_part(patches, K, cameras)[0])
            window = torch.stack(list(self.memory.tokens))[None]
            tokens = self.second_part(window, cameras[None, -window.shape[1] :])[0]
            return self.pictures(tokens[[len(tokens) - 1 - b for b in back]])
