"""How busy the computer is during the drives: load, memory, power and temperature of the card, twice a second.

    ros2 run treadmap_robot load        robot.launch.py starts it, nobody has to do it by hand

Together with /eye/ways, which holds the time of every image and the seconds that the network needed, the recording
shows whether a network works in real time and what it costs. On a Jetson the numbers come from tegrastats, on other
computers from nvidia-smi. Without both, only the processor is watched. Nothing depends on this node.

/computer/info    once, kept: kind of computer, power mode, software
/computer/load    gpu (%), memory and memory_all (MB), power (W), gpu_temperature (degrees), cpu (%), text (the line as it came)
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from . import messages as m

INFO, LOAD = "/computer/info", "/computer/load"
SMI = "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"


def run(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def first(pattern: str, text: str) -> float | None:
    found = re.search(pattern, text)
    return float(found.group(1)) if found else None


def read_tegrastats(line: str) -> dict:
    """One line of tegrastats. The power is that of the whole module: the sum of its rails, without the ones of 5 V."""
    rails = {name: float(now) / 1000 for name, now in re.findall(r"(V[A-Z]+_\w+) (\d+)mW", line)}
    whole = [w for name, w in rails.items() if not name.startswith("VIN")]
    cores = [float(c) for c in re.findall(r"(\d+)%@\d+", (re.search(r"CPU \[([^\]]*)\]", line) or [""])[0])]
    memory = re.search(r"RAM (\d+)/(\d+)MB", line)
    return dict(
        gpu=first(r"GR3D_FREQ (\d+)%", line),
        memory=float(memory.group(1)) if memory else None,
        memory_all=float(memory.group(2)) if memory else None,
        power=round(sum(whole), 2) if whole else None,
        gpu_temperature=first(r"(?i)gpu@([\d.]+)C", line),
        cpu=round(sum(cores) / len(cores), 1) if cores else None,
    )


def read_smi(line: str) -> dict:
    def number(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    values = [number(v) for v in line.split(",")] + [None] * 5
    return dict(gpu=values[0], memory=values[1], memory_all=values[2], power=values[3], gpu_temperature=values[4])


class Processor:
    """Load of the processor since the last question, from /proc/stat."""

    def __init__(self):
        self.last = (0, 0)

    def __call__(self) -> float | None:
        try:
            values = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
        except (OSError, ValueError):
            return None
        idle, whole = values[3] + values[4], sum(values)
        (last_idle, last_whole), self.last = self.last, (idle, whole)
        return round(100 * (1 - (idle - last_idle) / max(whole - last_whole, 1)), 1)


def computer() -> dict:
    """What the times of the paper have to name: kind of computer, power mode, software."""
    model = Path("/proc/device-tree/model")
    release = Path("/etc/nv_tegra_release")
    card = run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader") if shutil.which("nvidia-smi") else ""
    return dict(
        model=model.read_text().strip("\0\n ") if model.exists() else platform.machine(),
        card=card,
        jetpack=release.read_text().split("\n")[0].strip("# ") if release.exists() else "",
        power_mode=run("nvpmodel", "-q").replace("\n", " ") if shutil.which("nvpmodel") else "",
        cores=os.cpu_count(),
        system=platform.release(),
    )


class Load(Node):
    def __init__(self):
        super().__init__("load")
        self.info, self.load = self.create_publisher(String, INFO, m.KEPT), self.create_publisher(String, LOAD, m.NEWEST)
        self.info.publish(m.pack(computer()))
        self.processor, self.child, self.ended = Processor(), None, False
        threading.Thread(target=self.watch, daemon=True).start()

    def tell(self, values: dict, text: str = "") -> None:
        cpu = self.processor()
        if values.get("cpu") is None:
            values["cpu"] = cpu
        self.load.publish(m.pack(dict(values, time=round(time.time(), 3), text=text)))

    def watch(self) -> None:
        if shutil.which("tegrastats"):
            command, read = ["tegrastats", "--interval", "500"], read_tegrastats
        elif shutil.which("nvidia-smi"):
            command, read = ["nvidia-smi", "--query-gpu=" + SMI, "--format=csv,noheader,nounits", "-lms", "500"], read_smi
        else:
            command, read = None, None
        while not self.ended:
            if command:
                try:
                    self.child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                    for line in self.child.stdout:
                        if self.ended:
                            return
                        self.tell(read(line), line.strip())
                except Exception as error:  # this node only watches, it must never disturb anything
                    if not self.ended:
                        self.get_logger().warning(f"{command[0]}: {error}")
                time.sleep(2.0)
            else:
                self.tell({})
                time.sleep(0.5)

    def end(self) -> None:
        self.ended = True
        if self.child and self.child.poll() is None:
            self.child.terminate()


def main() -> None:
    rclpy.init()
    node = Load()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.end()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
