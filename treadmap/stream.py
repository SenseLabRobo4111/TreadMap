"""TreadMap: one image after the other goes in, the ground that is seen and the ground that carries come out."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pi3.models.pi3x import Pi3X
from safetensors.torch import load_file
from torch import Tensor

from .config import Config
from .local import LocalCorrection
from .memory import Readings, SizeMemory, link
from .network import GroundWeights, TwoPartTrunk
from .rulers import Lens, PathReading, PathRuler, StandingPlane, View, read_contacts
from .traversability import Traversability, TraversabilityHead, VehicleSize, Ways, arcs

PI3X = "yyfz233/Pi3X"  # weights of Pi3X on Hugging Face, CC BY-NC 4.0
PI3X_REVISION = "bb1deea4d7423de5b30691739cb451a3f57dc1d5"  # the version that our weights belong to
WEIGHTS = "treadmap.safetensors"
Array = np.ndarray | Tensor


@dataclass
class Ground:
    """The ground in front of the vehicle, drawn from the newest image and everything before it."""

    depth_seen: Tensor  # ground that is seen, metres along the optical axis (rows, columns of the image)
    depth_carries: Tensor  # ground that carries the vehicle, the same shape
    size: float  # log of the metres per unit of the trunk
    gap: float  # log of depth_carries / depth_seen, one number for the whole image
    expected_error: tuple[float, float]  # expected relative error of the size of both depths, 0.02 = 2 %
    share: float  # share of the weights that were trained off road, 0.35 to 1
    readings: Readings  # what the single rulers have said
    traversability: Traversability | None = None  # of the ways, if a vehicle was given


@dataclass
class Seen:
    """What is kept of an image."""

    rotation: Tensor  # from the axes of the camera to fixed axes (3, 3)
    place: Tensor  # camera in the fixed axes, metres from the first image (3)
    driven: float  # way of the camera since the first image, metres
    features: Tensor  # features for the comparison along the path (channels, rows, columns)
    picture: Tensor | None = None  # log depth in the unit of the trunk, before any correction (rows, columns)


@dataclass
class Drawing:
    """The new picture and everything that it is held against. Pictures: log depth in the unit of the trunk."""

    picture: Tensor  # of the new image (rows, columns)
    again: dict[int, Tensor]  # of earlier images, by images back, from the present window
    before: list[Tensor]  # of the earlier images from their own windows, the last image first
    view: View
    plane: StandingPlane


class PathMemory:
    """The last images along the driven path."""

    def __init__(self, config: Config):
        self.config = config
        self.images: deque[Seen] = deque(maxlen=config.kept_images)
        self.origin: Tensor | None = None

    def add(self, R: Tensor, C: Tensor, features: Tensor) -> None:
        """Takes in a new image. R, C: as in TreadMap.step, C with 64 bits in the main memory."""
        self.origin = C if self.origin is None else self.origin
        place = (C - self.origin).to(R)
        last = self.images[-1] if self.images else None
        driven = last.driven + float((place - last.place).norm()) if last else 0.0
        self.images.append(Seen(R, place, driven, features))

    def cameras(self, height: float) -> Tensor:
        """From the axes of the new camera to those of each camera in the memory of the trunk (images, 4, 4).

        Lengths are in the unit of the trunk: six times the middle step between the images.
        """
        c, new = self.config, self.images[-1]
        near = list(self.images)[-(c.memory_images + 1) :]
        R, C = torch.stack([q.rotation for q in near]), torch.stack([q.place for q in near])
        unit = C.new_tensor(c.unit_first * height)
        if len(near) > 1:
            unit = (c.unit_steps * (C[1:] - C[:-1]).norm(dim=-1).median()).clamp(min=c.unit_min * height)
        cameras = torch.eye(4).to(C).repeat(len(near), 1, 1)
        cameras[:, :3, :3] = R.transpose(1, 2) @ new.rotation
        cameras[:, :3, 3] = -torch.einsum("tab,ta->tb", R, (C - new.place) / unit)
        return cameras

    def behind(self, height: float) -> dict[int, int]:
        """Earlier images at fixed distances behind the new one, as index in the memory: steps back."""
        c, chosen = self.config, {}
        back = self.images[-1].driven - np.array([q.driven for q in self.images])[:-1]
        for steps in c.look_back if len(back) else ():
            wanted = steps * c.look_back_step * height
            i = int(np.argmin(np.abs(back - wanted)))
            if abs(back[i] - wanted) < c.look_back_slack * wanted and i not in chosen:
                chosen[i] = steps
        return chosen

    def view(self, lens: Lens, up: Tensor, height: float, context: Tensor) -> View:
        """The new image and the earlier ones that it is compared with. context: of the path ruler."""
        new, chosen = self.images[-1], self.behind(height)
        old = [self.images[i] for i in chosen]
        rotations = torch.stack([q.rotation for q in old]) if old else new.rotation[None][:0]
        places = torch.stack([q.place for q in old]) if old else new.place[None][:0]
        return View(
            lens=lens,
            up=up,
            height=height,
            features=new.features,
            context=context,
            earlier=torch.stack([q.features for q in old]) if old else new.features[None][:0],
            turn=rotations.transpose(1, 2) @ new.rotation,
            way=torch.einsum("tab,ta->tb", rotations, new.place - places),
            steps=torch.tensor(list(chosen.values()), device=up.device),
        )


class TreadMap:
    """The complete method as a stream. It keeps a fixed number of images, so its state never grows."""

    def __init__(
        self,
        trunk: TwoPartTrunk,
        path_ruler: PathRuler,
        size_memory: SizeMemory,
        local_correction: LocalCorrection,
        config: Config = Config(),
        head: TraversabilityHead | None = None,
    ):
        self.config = config
        self.head = head.eval() if head else None
        self.device = next(trunk.parameters()).device
        self.trunk = trunk.eval()
        self.path_ruler = path_ruler.eval()
        self.size_memory = size_memory.eval().cpu()  # a few numbers per image, faster in the main memory
        self.local_correction = local_correction.eval()
        self.reset()

    @classmethod
    def from_pretrained(cls, weights: str | Path, pi3x: str | Path = PI3X, device: str | None = None) -> TreadMap:
        """Loads the method.

        weights: file treadmap.safetensors or the folder with it. pi3x: folder with the released weights of Pi3X
        (config.json, model.safetensors) or their name on Hugging Face, from where they are loaded once.
        device: "cuda" or "cpu", by default the graphics card if there is one.
        """
        config, device = Config(), device or ("cuda" if torch.cuda.is_available() else "cpu")
        changes, looks, small = load_parts(Path(weights))
        released = Pi3X.from_pretrained(str(pi3x), revision=PI3X_REVISION if str(pi3x) == PI3X else None)
        trunk = TwoPartTrunk(released, config).to(device)
        trunk.requires_grad_(False)
        trunk.ground_weights = GroundWeights(trunk, changes, looks, config)
        modules = PathRuler(config), SizeMemory(config), LocalCorrection(config)
        for module, part in zip(modules, ("path_ruler", "size_memory", "local_correction")):
            module.load_state_dict(small[part])
            module.requires_grad_(False).to(device)
        head = None
        if "traversability" in small:  # files before version 1.1 have no head
            head = TraversabilityHead()
            head.load_state_dict(small["traversability"])
            head.requires_grad_(False).to(device)
        return cls(trunk, *modules, config, head)

    def reset(self) -> None:
        """Forgets everything about the drive so far. Call it before every new drive."""
        self.path = PathMemory(self.config)
        self.trunk.reset()
        self.size_memory.reset()
        if self.head:
            self.head.reset()

    @torch.no_grad()
    def step(
        self,
        image: Array,
        K: Array,
        R: Array,
        C: Array,
        up: Array,
        height: float,
        touched: tuple[Array, Array, Array],
        signals: Array,
        level: np.ndarray | None = None,
        vehicle: VehicleSize | None = None,
        ways: Ways | None = None,
    ) -> Ground:
        """Takes in the next image of the drive and draws the ground in front of the vehicle.

        The images should follow each other after about 0.5 m of driving. Arrays may come from numpy or torch.
        Axes of the camera: x to the right, y down, z forward along the optical axis.

        image: colours red, green, blue, either bytes (320, 512, 3) or numbers in 0..1 (3, 320, 512). The
            distortion of the lens is already taken out.
        K: lens matrix (3, 3) in pixels of this image. The middle of the first pixel lies at (0.5, 0.5).
        R: attitude of the camera on the own path (3, 3). It turns vectors from the axes of the camera into fixed
            axes, which stay the same for the whole drive.
        C: place of the camera in the same fixed axes (3), metres. Any origin.
        up: direction away from the ground in the axes of the camera (3), length one. It is the normal of the
            plane on which the wheels stand, along the direction of travel.
        height: distance of the camera from this plane, metres.
        touched: places that a wheel has touched up to now and that were seen in earlier images, three arrays:
            how many images ago each place was seen (places), whole numbers from 1 to 13,
            where it was in that image (places, 2), right and down, from -1 to 1 over the whole image,
            natural log of its true distance from that camera along the optical axis (places), metres.
            All three may be empty.
        signals: four numbers about the image as contact.picture_signals returns them. Two of them are used: the
            first one, the turn of the vehicle since the last image (degrees per metre / 20), and the last one,
            the sharpness (log(1 + variance of the Laplacian of the grey image) / 6 - 1).
        level: from the axes of the camera to level axes (4, 4), see contact.level_axes. Only the traversability
            head needs it.
        vehicle: size of a vehicle. If it is given, the head judges its ways. ways: places of its middle in level
            axes, by default the 13 arcs of the paper.
        """
        c, height = self.config, float(height)
        image = as_image(image, self.device, c)
        K, R, up = (torch.as_tensor(v, dtype=torch.float32, device=self.device) for v in (K, R, up))
        features, context = self.path_ruler.features(image[None])
        self.path.add(R, torch.as_tensor(C, dtype=torch.float64, device="cpu"), features[0])
        links = [j for j in c.links if j < min(len(self.path.images), c.window)]
        picture, *again = self.trunk(image, K, self.path.cameras(height), [0, *links])
        lens = Lens(K, c.image_size)
        drawing = Drawing(
            picture=picture,
            again=dict(zip(links, again)),
            before=[q.picture for q in reversed(self.path.images)][1:],
            view=self.path.view(lens, up, height, context[0]),
            plane=StandingPlane(lens, up, height, c),
        )
        self.path.images[-1].picture = picture
        readings, by_path = read_rulers(self.path_ruler, drawing, touched, signals)
        size, carries, error, carries_error = self.size_memory(readings)[0].tolist()
        share = self.trunk.ground_weights.share if self.trunk.ground_weights else 0.0
        log_depth = picture + size + bend(self.local_correction, drawing, by_path, size, share)
        depth = F.interpolate(log_depth.exp()[None, None], size=c.image_size, mode="bilinear", align_corners=False)
        seen = depth[0, 0].clamp(0, c.max_depth)
        return Ground(
            depth_seen=seen,
            depth_carries=(depth[0, 0] * math.exp(carries - size)).clamp(0, c.max_depth),
            size=size,
            gap=carries - size,
            expected_error=(math.exp(error), math.exp(carries_error)),
            share=share,
            readings=readings,
            traversability=self.judge(image, seen, K, R, C, level, vehicle, ways),
        )

    def judge(
        self,
        image: Tensor,
        depth: Tensor,
        K: Tensor,
        R: Tensor,
        C: Array,
        level: np.ndarray | None,
        vehicle: VehicleSize | None,
        ways: Ways | None,
    ) -> Traversability | None:
        """Shows the newest image to the traversability head and lets it judge the ways. Arguments: see step."""
        if self.head is None:
            if vehicle is not None:
                raise ValueError("These weights have no traversability head. It is part of version 1.1")
            return None
        camera = np.eye(4)
        camera[:3, :3], camera[:3, 3] = R.cpu().numpy(), np.asarray(C, float)
        image = (image * 255).round().byte()
        self.head.keep(image, depth, camera)
        if vehicle is None:
            return None
        if level is None:
            raise ValueError("The traversability head needs the level axes, see contact.level_axes")
        patches = self.trunk.patches.unflatten(0, self.config.patches)
        height = float(np.linalg.norm(level[:3, 3]))
        return self.head(image, patches, K, level, height, vehicle, ways or arcs(vehicle))


def load_parts(path: Path) -> tuple[dict[str, Tensor], Tensor, dict[str, dict[str, Tensor]]]:
    """Changed weights of the trunk, looks of the training images, and the weights of every small part."""
    tensors = load_file(path / WEIGHTS if path.is_dir() else path)
    looks, parts = tensors.pop("looks"), {}
    for name, tensor in tensors.items():
        part, _, rest = name.partition(".")
        parts.setdefault(part, {})[rest] = tensor
    return parts.pop("trunk"), looks, parts


def as_image(image: Array, device: torch.device, config: Config) -> Tensor:
    """An image as numbers in 0..1 (3, rows, columns)."""
    image = torch.as_tensor(image, device=device)
    image = image.permute(2, 0, 1).float() / 255 if image.dtype == torch.uint8 else image.float()
    if image.shape != (3, *config.image_size):
        rows, columns = config.image_size
        raise ValueError(f"The image has the shape {tuple(image.shape)}, not {rows} rows and {columns} columns")
    return image


def on_patches(picture: Tensor, config: Config) -> Tensor:
    """Mean of a picture over every patch of the trunk (rows, columns of the patches)."""
    return F.adaptive_avg_pool2d(picture[None, None], config.patches)[0, 0]


def read_rulers(
    ruler: PathRuler, drawing: Drawing, touched: tuple[Array, Array, Array], signals: Array
) -> tuple[Readings, PathReading]:
    """Holds the new picture against everything that the vehicle knows. touched, signals: see TreadMap.step.

    Returns all readings, and the reading of the path with its complete size (metres per unit of the trunk).
    """
    c, plane = ruler.config, drawing.plane
    level = plane.mean(plane.guess - on_patches(drawing.picture, c))
    metres = drawing.picture + level
    path = ruler(drawing.view, F.interpolate(metres[None, None], size=c.feature_size, mode="area")[0, 0])
    near = plane.read(on_patches(metres, c) + path.size)
    touched = [v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for v in touched]
    contact, contact_count = read_contacts(touched, drawing.before, c)
    links, spread = torch.full((2, len(c.links)), math.nan)
    for j, now in drawing.again.items():
        i = c.links.index(j)
        links[i], spread[i] = link(drawing.before[j - 1], now, plane.ground, c.link_every)
    path = path._replace(size=level + path.size)
    readings = Readings(
        level=level,
        path=path.size,
        path_log_error=path.log_error,
        path_found=torch.tensor(path.found),
        plane=path.size + near.size,
        plane_log_spread=near.log_spread,
        plane_found=near.found,
        links=links,
        link_spread=spread,
        contact=contact,
        contact_count=contact_count,
        turn=torch.tensor(float(signals[0])),
        sharpness=torch.tensor(float(signals[-1])),
    )
    return readings.batch_of_one(), path


def bend(correction: LocalCorrection, drawing: Drawing, by_path: PathReading, size: float, share: float) -> Tensor:
    """Correction of the log depth of single places (rows, columns). It changes the shape, not the size.

    size: log of the metres per unit of the trunk, from the memory. share: of the weights that were trained off
    road. The correction was learned on known ground, so it only counts there.
    """
    c, view = correction.config, drawing.view
    if len(view.earlier) < 2:
        return torch.zeros_like(drawing.picture)
    path = float(by_path.size)
    sure = by_path.found and float(by_path.log_error) < c.path_trust and abs(path - size) < c.path_agree
    fields = correction(view, drawing.picture + (path if sure else size), by_path.tilts)[None, None]
    patches = F.interpolate(fields, size=c.patches, mode="bilinear", align_corners=False)[0, 0]
    fields = (fields - drawing.plane.mean(patches)) * max(0.0, (share - c.share_min) / (1 - c.share_min))
    return F.interpolate(fields, size=drawing.picture.shape, mode="bilinear", align_corners=False)[0, 0]
