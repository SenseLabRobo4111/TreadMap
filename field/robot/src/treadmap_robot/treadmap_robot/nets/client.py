"""Starts the process of a network, talks to it and watches its sign of life."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import yaml

from .wire import pack, unpack

JETSON = Path("/etc/nv_tegra_release").exists()


def folders(values, robot: str):
    """Puts the folder of this software for ${ROBOT} and the one of the weights for ${MODELS}."""
    if isinstance(values, str):
        models = os.environ.get("MODELS", robot + "/../models")
        return os.path.normpath(values.replace("${ROBOT}", robot).replace("${MODELS}", models)) if "/" in values else values
    if isinstance(values, list):
        return [folders(v, robot) for v in values]
    return {k: folders(v, robot) for k, v in values.items()} if isinstance(values, dict) else values


def network_settings(file: Path, name: str, **changes) -> dict:
    robot = os.environ.get("ROBOT", str(Path(__file__).resolve().parents[4]))
    part = yaml.safe_load(file.read_text())[name]
    part.update(changes)
    return folders(part, robot)


class NetProcess:
    """One network. ask() waits for the answer, everything else can be used beside it."""

    def __init__(self, name: str, settings: dict, log: Path, device: str = "cuda"):
        self.name, self.settings = name, settings
        folder = Path(tempfile.mkdtemp(prefix="treadmap_"))
        self.socket = str(folder / "net")
        missing = [p for k in ("weights", "pi3x", "python") if (p := settings.get(k)) and not Path(p).exists()]
        self.problem = f"{name}: not on this computer: {', '.join(missing)}" if missing else ""
        self.line = self.process = None
        self.beat_at, self.asked_at = -1e9, None
        self.lock, self.judge_lock, self.judge_line = threading.Lock(), threading.Lock(), None
        if self.problem:
            return
        environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
        environment.pop("PYTHONPATH", None)  # the network has its own Python and must not see the one of ROS
        if not JETSON:  # shared memory has no such segments
            environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        robot = os.environ.get("ROBOT", str(Path(__file__).resolve().parents[4]))
        environment.setdefault("TORCH_HOME", robot + "/envs/torch_home")  # MapAnything keeps a small part of its code there
        server = Path(__file__).with_name("server.py")
        command = [settings["python"], "-W", "ignore", "-u", str(server), "--net", name, "--settings", json.dumps(settings),
                   "--socket", self.socket, "--device", device]  # fmt: skip
        self.log = open(log, "a")
        # The network ends with this program, also if it is killed: the kernel sends the signal.
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=environment, preexec_fn=die_with_parent)  # fmt: skip
        threading.Thread(target=self.connect, daemon=True).start()

    def connect(self) -> None:
        """Waits until the weights are loaded, then listens to the sign of life."""
        while self.process.poll() is None:
            try:
                self.line = self.line or Client(self.socket, "AF_UNIX")
                with Client(self.socket + ".alive", "AF_UNIX") as alive:
                    while True:
                        alive.recv_bytes()
                        self.beat_at = time.monotonic()
            except (FileNotFoundError, ConnectionRefusedError, EOFError, OSError):
                time.sleep(0.05)

    def ask(self, **message) -> dict:
        with self.lock:
            self.asked_at = time.monotonic()
            try:
                self.line.send_bytes(pack(message))
                answer = unpack(self.line.recv_bytes())
            finally:
                self.asked_at = None
        if "error" in answer:
            raise RuntimeError(str(answer["error"]))
        return answer

    def judge(self, **message) -> np.ndarray:
        """Log odds for places of the vehicle, beside a running ask()."""
        with self.judge_lock:
            self.judge_line = self.judge_line or Client(self.socket + ".judge", "AF_UNIX")
            self.judge_line.send_bytes(pack(message))
            answer = unpack(self.judge_line.recv_bytes())
        if "error" in answer:
            raise RuntimeError(str(answer["error"]))
        return answer["odds"]

    @property
    def loaded(self) -> bool:
        return self.line is not None and self.beat_at > 0

    def state(self, longest: float) -> tuple[bool, str]:
        """Lives the network? longest: seconds that one image may take."""
        now = time.monotonic()
        if self.problem:
            return False, self.problem
        if self.process.poll() is not None:
            return False, f"{self.name} has ended with {self.process.returncode}"
        if not self.loaded:
            return False, f"{self.name} is loading"
        if now - self.beat_at > 0.3:
            return False, f"{self.name} gives no sign of life"
        asked = self.asked_at
        if asked is not None and now - asked > longest:
            return False, f"{self.name} computes for more than {longest:.0f} s"
        return True, ""

    def end(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()


def die_with_parent(how: int = signal.SIGKILL) -> None:
    """The kernel sends this signal to a program when the one that has started it ends, whatever the reason (Linux)."""
    import ctypes

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(how))
