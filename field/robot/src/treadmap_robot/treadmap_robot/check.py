"""Looks at everything that a drive needs, before the drive. Every line says OK or CHECK.

    ros2 run treadmap_robot check                  sensors, guard, button, disk
    ros2 run treadmap_robot check --networks       every network: time per image, memory, and is its depth right?
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu, NavSatFix, PointCloud2
from std_msgs.msg import String

from . import messages as m
from .drives import base_folder
from .nets.client import network_settings
from .satellite import FIX, rtk_state, satellite_topics
from .settings import Settings, config_file

RATES = dict(image=20.0, imu=150.0, tracks=20.0, lidar=8.0)  # least messages per second


@dataclass
class Line:
    fine: bool
    what: str
    text: str
    hint: bool = False  # good to know, but no reason to wait

    def __str__(self) -> str:
        return f"{'HINT ' if self.hint else 'OK   ' if self.fine else 'CHECK'} {self.what:<18}{self.text}"


class Watch:
    """Counts the messages of a topic and compares their time stamps with the clock of this computer."""

    def __init__(self) -> None:
        self.at, self.late = deque(maxlen=2000), deque(maxlen=2000)
        self.last = None

    def add(self, message) -> None:
        self.at.append(time.monotonic())
        self.late.append(time.time() - m.seconds(message.header.stamp))
        self.last = message

    def rate(self, span: float = 3.0) -> tuple[float, float]:
        """Messages per second over the last seconds, and the longest gap."""
        now = time.monotonic()
        at = np.array([t for t in list(self.at) if now - t < span])  # a copy, the other thread goes on writing
        return (len(at) / span, float(np.diff(np.r_[at, now]).max())) if len(at) else (0.0, span)


class Checker:
    """Can be used by any node, the run manager uses it before every drive."""

    def __init__(self, node: Node, settings: Settings):
        self.node, self.s, t = node, settings, settings.topics
        self.watch = {k: Watch() for k in RATES}
        self.info = None
        self.guard: dict = {}
        self.guard_at = -1e9
        kinds = dict(image=Image, imu=Imu, tracks=TwistStamped, lidar=PointCloud2)
        for name, kind in kinds.items():
            node.create_subscription(kind, getattr(t, name), self.watch[name].add, m.SENSOR)
        node.create_subscription(CameraInfo, t.camera_info, lambda x: setattr(self, "info", x), m.SENSOR)
        node.create_subscription(String, m.GUARD, self.on_guard, m.NEWEST)
        self.satellites: dict[str, Watch] = {}

    def look_for_satellites(self) -> None:
        """Listens to every receiver that has appeared."""
        for name, kinds in self.node.get_topic_names_and_types():
            if FIX in kinds and name not in self.satellites:
                self.satellites[name] = Watch()
                self.node.create_subscription(NavSatFix, name, self.satellites[name].add, m.SENSOR)

    def satellite(self) -> list[Line]:
        """Only hints. The drives do not need satellites."""
        self.look_for_satellites()
        others = [n for n in satellite_topics(self.node.get_topic_names_and_types()) if n not in self.satellites]
        out = []
        for name, w in self.satellites.items():
            if w.last is None:
                out.append(Line(True, "satellites", f"nothing comes on {name}", True))
                continue
            x, c = w.last, w.last.position_covariance
            state = rtk_state(x.status.status, max(c[0], 0) ** 0.5, max(c[4], 0) ** 0.5)
            out.append(Line(True, "satellites", f"{w.rate()[0]:.0f} per second on {name}, {state}, accuracy {max(c[0], c[4], 0) ** 0.5:.2f} m", True))
        if not out:
            out = [Line(True, "satellites", f"no positions, but these topics: {', '.join(others)}" if others else "no satellite receiver found", True)]
        return out

    def on_guard(self, x: String) -> None:
        self.guard, self.guard_at = m.unpack(x), time.monotonic()

    def sensors(self) -> list[Line]:
        out = []
        for name, least in RATES.items():
            w, topic = self.watch[name], getattr(self.s.topics, name)
            rate, gap = w.rate()
            if not rate:
                out.append(Line(False, name, f"nothing comes on {topic}"))
                continue
            late = float(np.median(list(w.late))) if w.late else 0.0
            fine = rate >= least and gap < 0.5 and -0.05 < late < 0.5
            clock = "" if -0.05 < late < 0.5 else f", its clock is off by {late:+.1f} s"
            out.append(Line(fine, name, f"{rate:.0f} per second on {topic}, longest gap {gap:.2f} s{clock}"))
        out.append(self.lens())
        out.append(self.still())
        return out

    def lens(self) -> Line:
        x, s = self.info, self.s.sensors
        if x is None:
            return Line(False, "lens", f"nothing comes on {self.s.topics.camera_info}")
        k = np.array([x.k[0], x.k[4], x.k[2], x.k[5]])
        fine = (x.width, x.height) == tuple(s.image_size) and np.abs(k - s.lens).max() < 1
        return Line(fine, "lens", f"{x.width} x {x.height}, " + ("as calibrated" if fine else "NOT the calibrated one"))

    def still(self) -> Line:
        """Gravity has to point down through the robot: finds an inertial unit that is mounted in another way."""
        x = self.watch["imu"].last
        if x is None:
            return Line(False, "level", "no inertial data")
        a = x.linear_acceleration
        push = self.s.imu @ [a.x, a.y, a.z]
        lean = float(np.degrees(np.arccos(np.clip(push[2] / max(np.linalg.norm(push), 1e-6), -1, 1))))
        fine = lean < 12 and 8 < np.linalg.norm(push) < 12
        return Line(fine, "level", f"the robot leans by {lean:.0f} degrees, gravity {np.linalg.norm(push):.1f} m/s2")

    def programs(self) -> list[Line]:
        g, t = self.guard, self.s.topics
        lives = time.monotonic() - self.guard_at < 0.5
        out = [Line(lives, "guard", "runs" if lives else "does not run: ros2 launch treadmap_robot robot.launch.py")]
        if lives:
            n = g.get("listeners", 0)
            out.append(Line(n > 0, "robot listens", f"{n} programs listen to {t.command}" if n else f"nobody listens to {t.command}, the driver of the chassis is off or has another topic"))  # fmt: skip
            others = g.get("others", [])
            out.append(Line(not others, "only the guard", "no other program sends to the robot" if not others else f"ALSO SENDING: {', '.join(others)}"))  # fmt: skip
        button = self.node.count_publishers(m.BUTTON)
        out.append(Line(button == 1, "button", f"{button} button programs run" + ("" if button == 1 else ", it has to be one")))
        return out

    def disk(self, minutes: float = 3.0, rate: float = 85.0) -> Line:
        """Room for the next drive."""
        free = shutil.disk_usage(base_folder()).free / 1e9
        need = minutes * 60 * rate / 1000
        return Line(free > 1.5 * need, "disk", f"{free:.0f} GB free in {base_folder()}, enough for {free / need * minutes:.0f} minutes")

    def networks(self, names) -> list[Line]:
        out = []
        for name in names:
            s = network_settings(config_file("networks.yaml"), name)
            missing = [s[k] for k in ("python", "weights", "pi3x") if k in s and not os.path.exists(s[k])]
            out.append(Line(not missing, name, "weights and Python are there" if not missing else f"not there: {', '.join(missing)}"))
        return out


def sequence() -> list[dict]:
    """13 key images of a public drive (FoMo, CC BY 4.0) with everything that the networks get, 0.5 m apart. The last one
    also holds the depth maps that the three networks gave for it on the computer of the paper."""
    import cv2

    with np.load(Path(__file__).with_name("data") / "sequence.npz") as file:
        z = {k: file[k] for k in file.files}
    out = []
    for k in range(len(z["way"])):
        a, b = z["jpeg_start"][k : k + 2]
        c, d = z["touched_start"][k : k + 2]
        image = cv2.cvtColor(cv2.imdecode(z["jpeg"][a:b], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        one = dict(image=image, K=z["lens"], camera=z["camera"], time=float(k), way=z["way"][k])
        one |= {name: z[name][k] for name in ("attitude", "place", "R", "C", "up", "height", "signals", "level")}
        one |= {name: z[name][c:d] for name in ("touched_back", "touched_where", "touched_depth")}
        out.append(one)
    out[-1]["reference"] = {k[10:]: z[k].astype(np.float32) for k in z if k.startswith("reference_")}
    return out


def try_networks(names) -> list[Line]:
    """Loads every network once, times it on real images, and compares its depth with the one on the computer of the paper."""
    from .nets.client import NetProcess

    s, out, images = Settings(), [], sequence()
    v, slow = s.vehicle, 0.6 * s.eye.longest_computing  # 1.5 s, with the block for the Jetson 4.8 s
    size = dict(length=v.front + v.rear + 0.2, width=2 * v.half_width + 0.2, wheelbase=v.contact_length, track=2 * v.half_track,
                wheel_width=v.track_width, wheel_diameter=3 * v.step, clearance=v.clearance)  # fmt: skip
    for name in names:
        if out:
            print(out[-1], flush=True)
        print(f"      {name} is loading and computing ...", flush=True)
        part = dict(network_settings(config_file("networks.yaml"), name), vehicle=size)
        log = base_folder() / f"try_{name}.log"
        net, begin, seconds = NetProcess(name, part, log), time.monotonic(), []
        while not net.loaded and not net.problem and net.process.poll() is None and time.monotonic() - begin < 600:
            time.sleep(0.2)
        if not net.loaded:
            out.append(Line(False, name, f"{net.problem or 'does not start'}, look at {log}"))
            net.end()
            continue
        try:
            net.ask(reset=1)
            for one in images:
                a = net.ask(**{k: q for k, q in one.items() if k != "reference"}, want=1)
            off = 100 * float(np.median(np.abs(a["depth"][::2, ::2] / images[-1]["reference"][name] - 1)))
            for one in images[-10:]:  # the window is full now, and the card is warm
                seconds.append(float(net.ask(**{k: q for k, q in one.items() if k != "reference"}, want=1)["seconds"]))
            t = float(np.median(seconds))
            text = f"{t:.2f} s per image (median), {float(a.get('memory', 0)):.1f} GB, depth differs by {off:.2f} %"
            text += "" if off < 1 else ", MORE THAN 1 %: not the network of the paper"
            late = ", TOO SLOW for a drive" + (": take the block `instead` in robot.yaml" if slow < 2 else "")
            out.append(Line(t < slow and off < 1, name, text + ("" if t < slow else late)))
        except RuntimeError as fault:
            out.append(Line(False, name, f"{str(fault).strip().splitlines()[-1][:100]}, look at {log}"))
        net.end()
    print(out[-1], flush=True)
    return out


def main() -> None:
    if "--networks" in sys.argv:  # once after the installation, with the internet, and whenever something was changed
        names = [n for n in ("treadmap", "pi3x", "mapanything") if n in sys.argv] or ["treadmap", "pi3x", "mapanything"]
        sys.exit(any(not x.fine for x in try_networks(names)))  # `check --networks pi3x` takes only one
    rclpy.init()
    node = Node("check")
    checker = Checker(node, Settings())
    print("listens for five seconds ...")
    end = time.monotonic() + 5
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        if end - time.monotonic() > 3:
            checker.look_for_satellites()
    lines = checker.sensors() + checker.programs() + [checker.disk()] + checker.satellite()
    lines += checker.networks(["treadmap", "pi3x", "mapanything"])
    print("\n".join(map(str, lines)))
    bad = sum(not x.fine for x in lines)
    print("everything is fine" if not bad else f"{bad} lines need a look")
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
