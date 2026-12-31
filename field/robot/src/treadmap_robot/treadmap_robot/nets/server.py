"""One network as a process of its own. The eye node starts it, nobody has to call it by hand.

    python server.py --net treadmap --settings networks.yaml.json --socket /run/user/1000/treadmap_net

Every network runs as in the paper and as in the simulation: released weights, windows of the last 12 key images for
Pi3X and MapAnything, a stream for TreadMap, the lens, and the own path from tracks and inertial unit.

Messages: image (a new key image, want = 0 only remembers it) -> depth of the visible ground in metres, foretold sinkage
in metres, seconds. judge (places of the vehicle on the own path) -> log odds that it cannot stand there, nan where no
image of the last metres has seen the ground. reset. Beside the messages, a second socket gets a sign of life ten times
a second.
"""

import argparse
import contextlib
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import deque
from multiprocessing.connection import Listener

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wire import pack, unpack  # noqa: E402

WINDOW = 12  # key images
JOINED = 4.0  # metres of way whose images may judge a place, as the maps of the planner


def window_size(places: np.ndarray, path: np.ndarray) -> float:
    """Log scale that joins the camera places of a window with the own path: median over all pairs far enough apart."""
    if len(places) < 2:
        return 0.0
    i, j = np.triu_indices(len(places), 1)
    a, b = np.linalg.norm(places[i] - places[j], axis=1), np.linalg.norm(path[i] - path[j], axis=1)
    k = (a > min(2.0, 0.6 * a.max())) & (b > 1e-6)
    return float(np.median(np.log(a[k] / b[k]))) if k.any() else 0.0


class Window:
    """What the two rivals share: the last 12 key images with the poses of their camera on the own path."""

    def reset(self) -> None:
        self.images, self.R, self.C = [], [], []

    def add(self, m: dict) -> None:
        self.K, camera = m["K"], m["camera"]
        self.images.append(self.ready(m["image"]))
        self.R.append(m["attitude"] @ camera[:3, :3])
        self.C.append(m["place"] + m["attitude"] @ camera[:3, 3])
        self.images, self.R, self.C = self.images[-WINDOW:], self.R[-WINDOW:], self.C[-WINDOW:]

    def poses(self) -> np.ndarray:
        """Camera poses in the axes of the first camera of the window."""
        T = np.tile(np.eye(4), (len(self.C), 1, 1))
        T[:, :3, :3], T[:, :3, 3] = np.array(self.R), np.array(self.C)
        return np.linalg.inv(T[0]) @ T

    def ready(self, image: np.ndarray):
        return image.copy()


class Pi3XNet(Window):
    def __init__(self, s: dict, device: str):
        import torch
        from pi3.models.pi3x import Pi3X

        self.torch, self.device = torch, device
        Pi3X._chunked_conv_head.__defaults__ = (3,)  # computes its last layers in portions, which saves memory
        self.net = Pi3X.from_pretrained(s["weights"]).eval().to(device)
        self.reset()

    def ready(self, image: np.ndarray):
        t = self.torch.from_numpy(image.copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        t = self.torch.nn.functional.interpolate(t, size=(322, 518), mode="bicubic", antialias=True)
        return t.clamp(0, 1)[0]

    def __call__(self):
        torch, n = self.torch, len(self.images)
        K = self.K.copy()
        K[0] *= 518 / 512
        K[1] *= 322 / 320
        K = torch.from_numpy(K).float().to(self.device)[None, None].expand(1, n, 3, 3)
        poses = torch.from_numpy(self.poses()).float().to(self.device)[None]
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            out = self.net(imgs=torch.stack(self.images)[None], intrinsics=K, poses=poses)
        places = out["camera_poses"][0, :, :3, 3].float().cpu().numpy()
        z = out["local_points"][0, -1, ..., 2].float() * math.exp(window_size(np.array(self.C), places))
        z = torch.nn.functional.interpolate(z[None, None], size=(320, 512), mode="bilinear", align_corners=False)
        return z[0, 0].clamp(0.05, 80).cpu().numpy(), 0.0


class MapAnythingNet(Window):
    def __init__(self, s: dict, device: str):
        import torch
        from mapanything.models import MapAnything
        from mapanything.utils.image import preprocess_inputs

        self.torch, self.prepare, self.device = torch, preprocess_inputs, device
        self.net = MapAnything.from_pretrained(s["weights"]).eval().to(device)
        self.reset()

    def __call__(self):
        torch = self.torch
        views = [dict(img=image, intrinsics=self.K.astype(np.float32), camera_poses=pose.astype(np.float32),
                      is_metric_scale=torch.tensor([True])) for image, pose in zip(self.images, self.poses())]  # fmt: skip
        with torch.no_grad():
            out = self.net.infer(self.prepare(views), memory_efficient_inference=True, minibatch_size=1, use_amp=self.device == "cuda",
                                 amp_dtype="bf16", apply_mask=False, mask_edges=False)[-1]  # fmt: skip
        depth = out["depth_z"][0, ..., 0].float().cpu().numpy()
        rows, columns = depth.shape
        size = max(columns / 512, rows / 320)
        v = ((np.arange(320) + 0.5) * size - (320 * size - rows) / 2).astype(int).clip(0, rows - 1)
        u = ((np.arange(512) + 0.5) * size - (512 * size - columns) / 2).astype(int).clip(0, columns - 1)
        return depth[np.ix_(v, u)], 0.0


class TreadMapNet:
    """TreadMap as a stream. The eye gives everything that TreadMap.step() needs (travel.py)."""

    def __init__(self, s: dict, device: str):
        import torch
        from treadmap import TreadMap
        from treadmap import traversability as tv

        self.torch, self.tv, self.device, self.s = torch, tv, device, s
        self.net = TreadMap.from_pretrained(s["weights"], s["pi3x"], device)
        self.size = tv.VehicleSize(**s["vehicle"])
        self.change = threading.Lock()  # judge() runs in a thread of its own, while the next image is computed
        self.side = torch.cuda.Stream() if device == "cuda" else None  # so that it does not wait for that image
        self.reset()

    def reset(self) -> None:
        self.net.reset()
        with self.change:
            self.seen: deque = deque()

    def add(self, m: dict) -> None:
        touched = m["touched_back"], m["touched_where"], m["touched_depth"]
        out = self.net.step(m["image"], m["K"], m["R"], m["C"], m["up"], float(m["height"]), touched, m["signals"], level=m["level"])  # fmt: skip
        self.sinkage = float((1 - math.exp(-out.gap)) * float(m["height"]))
        safe = float(self.s.get("deeper", 0.0)) * float(out.expected_error[1])  # as in the simulation, on the safe side
        self.reckoned = float((1 - math.exp(-(out.gap + safe))) * float(m["height"]))
        self.depth = out.depth_seen
        if self.net.head is not None:
            self.look(m)

    def __call__(self):
        return self.depth.float().cpu().numpy(), self.sinkage

    # The traversability output in two steps: look() once for every key image, judge() for any places. Together they
    # are TraversabilityHead.forward() and HeadNetwork.forward() of the package, see same().

    def look(self, m: dict) -> None:
        """First step: maps of features of the newest image, and where they lie on the own path of the tracks."""
        torch, tv, head, F = self.torch, self.tv, self.net.head, self.torch.nn.functional
        K = torch.as_tensor(m["K"], dtype=torch.float32, device=self.device)
        image = torch.as_tensor(m["image"], device=self.device).permute(2, 0, 1).byte()
        clearance = max(self.size.clearance - max(self.reckoned, 0.0), self.s["smallest_clearance"])
        vehicle = tv.VehicleSize(**dict(self.s["vehicle"], clearance=clearance))
        patches = self.net.trunk.patches.unflatten(0, self.net.config.patches)
        with torch.no_grad():
            level = tv.draw_level_map(head.past(), K, m["level"], float(np.linalg.norm(m["level"][:3, 3])))
            turn = torch.as_tensor(m["level"][:3], dtype=torch.float32, device=self.device)
            features = ((patches.float() - head.patch_mean) @ head.patch_directions).clamp(-8, 8).permute(2, 0, 1)
            scene = tv.read_scene(image, head.kept[-1].log_depth, features, K, turn, level, vehicle)
            maps = []
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                for net in head.networks:
                    x = net.ground_in(scene.ground[None]) + net.patches_in(scene.patches[None])
                    x = x + net.picture_in(scene.columns(net.picture(scene.light, scene.geometry))[None])
                    x = F.silu(net.norm(net.blocks(x)))[0]
                    repaired = scene.height + vehicle.clearance * net.repair(x[None])[0, 0].float()
                    maps.append((F.pad(x.flatten(1), (0, 1)), repaired))
        attitude, up = m["attitude"], m["attitude"][2] / np.linalg.norm(m["attitude"][2])
        ahead = np.array([1.0, 0, 0]) - up[0] * up
        ahead /= np.linalg.norm(ahead)
        turned = attitude @ np.stack([ahead, np.cross(up, ahead), up]).T
        origin = m["place"] + attitude @ np.array([m["camera"][0, 3], 0, 0])
        if self.device == "cuda":
            torch.cuda.synchronize()  # the maps have to be finished before the other thread reads them
        one = dict(way=float(m["way"]), yaw=math.atan2(turned[1, 0], turned[0, 0]), origin=origin[:2],
                              vehicle=vehicle, maps=maps, filled=level.filled, known=torch.isfinite(level.middle),
                              whole=(image, patches, K, m["level"], float(np.linalg.norm(m["level"][:3, 3]))))  # fmt: skip
        with self.change:
            self.seen.append(one)
            while self.seen[-1]["way"] - self.seen[0]["way"] > JOINED:
                self.seen.popleft()

    def under(self, one: dict, ways):
        """Second step: log odds under the foot prints, and the share of each foot print that the image has seen."""
        torch, tv, F_ = self.torch, self.tv, []
        feet = tv.Footprints(one["vehicle"], ways, torch.device(self.device))
        values = feet.worst_values(one["filled"])
        with torch.no_grad(), torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            for net, (x, repaired) in zip(self.net.head.networks, one["maps"]):
                body, wheels = x[:, feet.body], x[:, feet.wheels[..., ::4]].mean(-1)
                read = [body.amax(-1), body.mean(-1), wheels.amax(-1), wheels.mean(-1)]
                for v in (values, feet.worst_values(repaired)):
                    read += [tv.compress(v).movedim(-1, 0), tv.compress(v.amax(-1))[None]]
                F_.append(net.judge(torch.cat([r.float() for r in read]).movedim(0, -1))[..., 0].float())
        return torch.stack(F_).mean(0).cpu().numpy(), feet.seen(one["known"]).cpu().numpy()

    def judge(self, m: dict) -> np.ndarray:
        """Log odds for places x, y, turn of the vehicle on the own path. The newest image that has seen most of the
        foot print decides, as in the simulation."""
        with self.change:
            known = list(self.seen)
        with self.torch.cuda.stream(self.side) if self.side else contextlib.nullcontext():
            return self.judge_with(known, m)

    def judge_with(self, known: list, m: dict) -> np.ndarray:
        x, y, t = (np.asarray(m[k], float).ravel() for k in ("x", "y", "turn"))
        out, left = np.full(len(x), np.nan, np.float32), np.arange(len(x))
        for one in known[::-1]:
            if not len(left):
                break
            c, s = math.cos(one["yaw"]), math.sin(one["yaw"])
            dx, dy = x[left] - one["origin"][0], y[left] - one["origin"][1]
            ahead, side = c * dx + s * dy, -s * dx + c * dy
            near = (ahead > 0.6) & (ahead < 11.4) & (np.abs(side) < 5.0)
            i = left[near]
            if not len(i):
                continue
            ways = self.tv.Ways(ahead[near][None], side[near][None], (t[i] - one["yaw"])[None], np.zeros(len(i)))
            odds, seen = self.under(one, ways)
            good = seen[0] >= self.tv.ENOUGH
            out[i[good]] = odds[0][good]
            left = np.setdiff1d(left, i[good], assume_unique=True)
        return out.reshape(np.shape(m["x"]))

    def same(self) -> float:
        """Largest difference of the log odds between the two steps and the output of the package, on its 13 arcs."""
        one = self.seen[-1]
        ways = self.tv.arcs(one["vehicle"])
        image, patches, K, level, height = one["whole"]
        whole = self.net.head(image, patches, K, level, height, one["vehicle"], ways)
        return float(np.abs(whole.log_odds.cpu().numpy() - self.under(one, ways)[0]).max())


class Stored:
    """The depth maps of the paper on a recorded drive, in place of a network. For tests without a card."""

    def __init__(self, s: dict, device: str):
        folder, drive = s["folder"], s["drive"]
        self.times = np.load(f"{folder}/cache_own/{drive}.npz")["t"]
        self.height = float(np.load(f"{folder}/cache_own/{drive}.npz")["Tc"][2, 3])
        with np.load(f"{folder}/pred/{s['method']}/{drive}.npz") as file:
            keys, self.maps = file["keys"], file["D"]
            self.gap = file["lc"] if "lc" in file.files else np.zeros(len(keys))
        self.known = np.flatnonzero(np.isfinite(self.maps[:, 160, 256]))
        self.at, self.seconds, self.answer = self.times[keys], float(s["seconds"]), None

    def reset(self) -> None:
        self.answer = None

    def add(self, m: dict) -> None:
        off = np.abs(self.at[self.known] - float(m["time"]))
        k = int(np.argmin(off))
        self.answer = int(self.known[k]) if off[k] < 0.02 else None

    def __call__(self):
        time.sleep(self.seconds)
        if self.answer is None:
            return None, 0.0
        k = self.answer
        return self.maps[k].astype(np.float32), float((1 - math.exp(-self.gap[k])) * self.height)


class Truth:
    """The true ground of the simulated robot, in place of a network."""

    def __init__(self, s: dict, device: str):
        from treadmap_robot.simworld import World

        self.folder = os.environ["TREADMAP_SIM"]
        with open(self.folder + "/world.json") as file:
            self.world = World(**json.load(file))
        self.seconds = float(s["seconds"])

    def reset(self) -> None:
        pass

    def add(self, m: dict) -> None:
        self.m = m

    def __call__(self):
        begin, m = time.perf_counter(), self.m
        rows = np.fromfile(self.folder + "/poses.bin", np.float64)
        rows = rows[: len(rows) // 13 * 13].reshape(-1, 13)
        row = rows[np.argmin(np.abs(rows[:, 0] - float(m["time"])))]
        pose = np.eye(4)
        pose[:3] = row[1:].reshape(3, 4)
        depth = self.world.depth(pose @ m["camera"], m["K"])
        time.sleep(max(0.0, self.seconds - (time.perf_counter() - begin)))
        return depth, 0.0


NETS = dict(treadmap=TreadMapNet, pi3x=Pi3XNet, mapanything=MapAnythingNet, stored=Stored, truth=Truth)


def beat(path: str) -> None:
    """The sign of life: one byte ten times a second for whoever listens."""
    listener = Listener(path, "AF_UNIX")
    while True:
        try:
            with listener.accept() as line:
                while True:
                    line.send_bytes(b".")
                    time.sleep(0.1)
        except (OSError, EOFError):
            continue


def judge_beside(path: str, net) -> None:
    """A second line only for judge(), so that ways can be judged while the network computes the next image."""
    listener = Listener(path, "AF_UNIX")
    while True:
        try:
            with listener.accept() as line:
                while True:
                    m, begin = unpack(line.recv_bytes()), time.perf_counter()
                    try:
                        answer = dict(odds=net.judge(m), seconds=time.perf_counter() - begin)
                    except Exception:
                        traceback.print_exc()
                        answer = dict(error=traceback.format_exc()[-1500:])
                    line.send_bytes(pack(answer))
        except (OSError, EOFError):
            continue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", choices=NETS, required=True)
    parser.add_argument("--settings", required=True, help="the settings of this network as JSON")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    s = json.loads(args.settings)
    sys.path[:0] = s["code"]
    for name in (args.socket, args.socket + ".alive", args.socket + ".judge"):
        if os.path.exists(name):
            os.unlink(name)
    listener = Listener(args.socket, "AF_UNIX")
    threading.Thread(target=beat, args=(args.socket + ".alive",), daemon=True).start()
    real, sync = args.net not in ("stored", "truth"), lambda: None
    if real and args.device == "cuda":
        import torch

        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(s["memory"]) / total))
        sync = torch.cuda.synchronize
    net = NETS[args.net](s, args.device)
    if hasattr(net, "judge"):
        threading.Thread(target=judge_beside, args=(args.socket + ".judge", net), daemon=True).start()
    print("READY", args.net, flush=True)
    while True:
        line = listener.accept()
        try:
            while True:
                m = unpack(line.recv_bytes())
                try:
                    begin = time.perf_counter()
                    if "reset" in m:
                        net.reset()
                        answer = dict(ok=1)
                    elif "same" in m:
                        answer = dict(same=net.same())
                    else:
                        net.add(m)
                        answer = dict(ok=1)
                        if int(m["want"]):
                            depth, sinkage = net()
                            sync()
                            answer = dict(sinkage=sinkage)
                            if depth is not None:
                                answer["depth"] = np.asarray(depth, np.float32)
                        answer["seconds"] = time.perf_counter() - begin
                        if real and args.device == "cuda":
                            answer["memory"] = torch.cuda.max_memory_reserved() / 1e9
                except Exception:
                    traceback.print_exc()
                    answer = dict(error=traceback.format_exc()[-1500:])
                line.send_bytes(pack(answer))
        except (EOFError, ConnectionResetError, BrokenPipeError):
            line.close()


if __name__ == "__main__":
    main()
