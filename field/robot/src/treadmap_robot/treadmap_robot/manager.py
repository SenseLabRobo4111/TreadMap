"""The run manager: which drive is next, start, recording, questions at the end, one line per drive.

    ros2 run treadmap_robot drives --plan      once: makes the list of the 27 drives from config/sites.yaml
    ros2 run treadmap_robot drives             every day: goes through the list

It can be closed at any time. Everything is in files (drives.py), and the next start goes on where it was.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_prefix
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String

from . import messages as m
from .check import Checker
from .drives import Drives, base_folder, length_of, read_points
from .load_node import LOAD
from .nets.client import die_with_parent
from .satellite import outside_pattern, satellite_topics, write_track
from .settings import Settings, config_file

NAMES = dict(treadmap="TreadMap", pi3x="Pi3X", mapanything="MapAnything")
LONGEST_LOADING = 240  # seconds


class Listener(Node):
    """Orders go out, states come in."""

    def __init__(self, settings: Settings):
        super().__init__("drives")
        self.order = self.create_publisher(String, m.ORDER, m.KEPT)
        self.stop = self.create_publisher(Bool, m.STOP, m.NEWEST)
        self.checker = Checker(self, settings)
        self.create_subscription(String, m.GUARD, self.on_guard, m.NEWEST)
        self.create_subscription(String, m.ALIVE, self.on_alive, m.NEWEST)
        self.create_subscription(String, m.PLAN, self.on_plan, m.NEWEST)
        self.create_subscription(String, LOAD, self.on_load, m.NEWEST)
        self.guard, self.alive, self.plan = {}, {}, {}
        self.alive_at = self.guard_at = -1e9
        self.notes: list[tuple[float, str, dict]] | None = None  # what is written down during a drive
        self.reached = 0.0  # percent of the way to the goal

    def on_guard(self, x: String) -> None:
        self.guard, self.guard_at = m.unpack(x), time.monotonic()
        if self.notes is not None:
            self.notes.append((time.monotonic(), "guard", self.guard))

    def on_alive(self, x: String) -> None:
        self.alive, self.alive_at = m.unpack(x), time.monotonic()
        if self.notes is not None:
            self.notes.append((time.monotonic(), "eye", self.alive))

    def on_plan(self, x: String) -> None:
        self.plan = m.unpack(x)
        if self.notes is not None and self.plan.get("run"):
            self.reached = max(self.reached, float(self.plan.get("reached", 0)))
            self.notes.append((time.monotonic(), "plan", {k: self.plan.get(k) for k in ("state", "image", "delay")}))

    def on_load(self, x: String) -> None:
        if self.notes is not None:
            self.notes.append((time.monotonic(), "load", m.unpack(x)))

    def send_order(self, row: dict | None) -> None:
        if row is None:
            self.order.publish(m.pack(dict(run="", open=False)))
            return
        self.order.publish(m.pack(dict(run=row["run"] + f"-{row['attempt']}", open=True, network=row["network"],
                                       points=read_points(row["points"]),
                                       half_width=float(row["half_width"]), seconds=float(row["seconds"]))))  # fmt: skip


class Program:
    """A program that belongs to the manager: network with eye, planner, recording. It ends with the manager, also if
    the manager is killed, so that no second one can run after a new start."""

    def __init__(self, command: list[str], log: Path):
        self.out = open(log, "a")
        # no keyboard for it: `ros2 bag record` would take the keys away that the persons press here
        self.p = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self.out, stderr=subprocess.STDOUT, start_new_session=True,
                                  preexec_fn=lambda: die_with_parent(signal.SIGINT))  # fmt: skip

    @property
    def runs(self) -> bool:
        return self.p.poll() is None

    def end(self, how: int = signal.SIGINT, wait: float = 15.0) -> None:
        if self.runs:
            os.killpg(self.p.pid, how)
            try:
                self.p.wait(wait)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)
        self.out.close()


# ------------------------------------------------------------------------------------------------------- questions


def ask(text: str, read=input) -> str:
    return read(text + " ").strip()


def ask_yes(text: str, read=input) -> bool:
    while True:
        a = ask(text + " [y/n]", read).lower()
        if a in ("y", "yes", "j", "是"):
            return True
        if a in ("n", "no", "否"):
            return False
        print("   please answer y or n")


def ask_number(text: str, low: float, high: float, read=input, empty: str | None = None, whole: bool = False) -> str:
    """A number in a sensible range. Several numbers with spaces are averaged, for sinkage left and right."""
    while True:
        a = ask(text, read).replace(",", ".")
        if a == "" and empty is not None:
            return empty
        try:
            numbers = [float(q) for q in a.split()]
        except ValueError:
            numbers = []
        if numbers and all(low <= q <= high for q in numbers) and not (whole and any(q % 1 for q in numbers)):
            v = sum(numbers) / len(numbers)
            return str(int(v)) if whole else f"{v:g}"
        print(f"   please a number from {low:g} to {high:g}")


def questions(facts: dict, read=input, limit: float = 1.5) -> dict:
    """What only a person can say. facts: what the programs have seen, shown as a help. limit: metres to the flag."""
    print("\n--- how was it? ---")
    print(f"    the programs say: planner {facts['planner_end']}, {facts['reached_percent']} % of the way to the goal, "
          f"{facts['driving_s']} s, largest tilt {facts['largest_tilt']} degrees, "
          f"{facts['guard_stops']} stops by the guard{' (' + facts['guard_reasons'] + ')' if facts['guard_reasons'] else ''}")  # fmt: skip
    while True:
        a = dict(counts="yes", why_not="")
        if not ask_yes("Does this drive count? Say n only if something outside went wrong (battery, wrong start, a person in the way)", read):  # fmt: skip
            a["counts"] = "no"
            while not a["why_not"]:
                a["why_not"] = ask("Why does it not count?", read)
        a["arrived"] = "yes" if ask_yes(f"Did it ARRIVE by itself, {limit:g} m from the goal flag or closer?", read) else "no"
        a["hits"] = ask_number("How many times did it HIT something? (0 = never)", 0, 50, read, whole=True)
        a["stuck"] = "yes" if ask_yes("Was it STUCK?", read) else "no"
        a["taken_over"] = ask_number("How many times did a person TAKE OVER or help? (0 = never)", 0, 50, read, whole=True)
        a["to_goal_m"] = ask_number("Distance to the goal flag at the end, by tape measure, in m", 0, 60, read)
        a["sinkage_cm"] = ask_number("SINKAGE of the tracks in cm, left and right with a space (Enter = not measured)", 0, 40, read, empty="")  # fmt: skip
        a["remark"] = ask("Remark (Enter = none)", read)
        if a["arrived"] == "yes" and (int(a["taken_over"]) or float(a["to_goal_m"]) > limit):
            print("   CAREFUL: you say it arrived by itself, but somebody took over, or it stands too far from the flag")
        shown = ", ".join(f"{k} {v}" for k, v in a.items() if v != "")
        if ask_yes(f"\n    {shown}\n    Is this right?", read):
            return a


def real_time(notes: list, first: float | None, last: float | None) -> dict:
    """Does the network work in real time, and what does it cost? From the first to the last motion of a drive.

    delay: from the time stamp of an image to the first choice of a way that rests on it. images_per_s: images whose
    ground came into use. waited: share of the time in which the planner let the robot stand until the next ground came.
    """
    if first is None or last is None or last - first < 1:
        return {}
    plans = [s for t, k, s in notes if k == "plan" and first <= t <= last]
    delays = {s["image"]: s["delay"] for s in plans if s["image"] is not None and s["image"] > 0}
    waits = [s["state"] == "waits for the network" for s in plans]
    out = dict(images_per_s=round(len(delays) / (last - first), 2))
    if delays:
        v = np.array(list(delays.values()), float)
        out |= dict(delay_s=round(float(np.median(v)), 3), delay_95_s=round(float(np.percentile(v, 95)), 3))
    if waits:
        out["waited_percent"] = round(100 * float(np.mean(waits)), 1)
    for name, key in (("gpu_percent", "gpu"), ("gpu_memory_mb", "memory"), ("power_w", "power")):
        v = [s[key] for t, k, s in notes if k == "load" and first <= t <= last and s.get(key) is not None]
        if v:
            out[name] = round(float(np.median(v)), 1)
    return out


# ----------------------------------------------------------------------------------------------------- the manager


class Manager:
    def __init__(self, site: str, record: bool = True, read=input):
        self.drives, self.site, self.record, self.read = Drives(), site, record, read
        self.settings = Settings()
        self.sites = yaml.safe_load((self.drives.folder / "sites_used.yaml").read_text())
        self.node = Listener(self.settings)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.spin, daemon=True).start()
        self.network = ""
        self.eye: Program | None = None
        self.planner: Program | None = None
        self.bag: Program | None = None
        self.satellites: Program | None = None

    def spin(self) -> None:
        try:
            self.executor.spin()
        except Exception:
            pass

    @property
    def log(self) -> Path:
        folder = base_folder() / datetime.now().strftime("%Y-%m-%d")
        folder.mkdir(exist_ok=True)
        return folder

    # programs

    def start_network(self, name: str) -> None:
        """One network is on the card at a time. It starts while the persons still answer questions or walk back."""
        dead = "has ended" in str(self.node.alive.get("text", "")) and self.node.alive.get("net") == name
        if self.network == name and not dead and self.eye and self.eye.runs and self.planner and self.planner.runs:
            return
        self.end_network()
        self.node.alive = {}
        programs = Path(get_package_prefix("treadmap_robot")) / "lib/treadmap_robot"
        self.eye = Program([str(programs / "eye"), "--net", name], self.log / "eye.log")
        self.planner = Program([str(programs / "planner")], self.log / "planner.log")
        self.network = name

    def end_network(self) -> None:
        for p in (self.eye, self.planner):
            if p:
                p.end()
        self.eye = self.planner = None
        self.network = ""

    def start_bag(self, folder: Path) -> None:
        if not self.record:
            return
        record = ["ros2", "bag", "record", "-s", "mcap", "-o"]
        satellites = satellite_topics(self.node.get_topic_names_and_types())
        out = outside_pattern(self.sites.get("record", {}).get("leave_out", ""), satellites)
        self.bag = Program([*record, str(folder / "bag"), "-a", *(["-x", out] if out else [])], folder / "recording.log")
        if satellites:  # kept apart, so that the raw positions can stay with the owners of the robot
            self.satellites = Program([*record, str(folder / "gnss"), *satellites], folder / "recording_gnss.log")

    def end_bag(self, folder: Path) -> str:
        """Ends the recording and looks at what is in it. Returns what is missing."""
        if self.satellites:
            self.satellites.end(wait=20)
            self.satellites = None
            try:
                print("    " + write_track(folder / "gnss", folder / "track_local.csv", self.settings.satellites.antenna))
            except Exception as fault:  # a drive never fails because of the satellites
                print(f"    HINT: no track_local.csv, {type(fault).__name__}")
        if not self.bag:
            return ""
        self.bag.end(wait=30)
        self.bag = None
        try:
            info = yaml.safe_load((folder / "bag/metadata.yaml").read_text())["rosbag2_bagfile_information"]
        except (FileNotFoundError, KeyError):
            return "the recording has no metadata, look at recording.log"
        count = {t["topic_metadata"]["name"]: t["message_count"] for t in info["topics_with_message_count"]}
        t = self.settings.topics
        needed = [t.image, t.imu, t.tracks, t.lidar, t.command, m.GUARD, m.WAYS, m.PLAN]
        missing = [name for name in needed if not count.get(name)]
        seconds = info["duration"]["nanoseconds"] / 1e9
        size = sum(f.stat().st_size for f in (folder / "bag").iterdir()) / 1e9
        print(f"    recording: {seconds:.0f} s, {size:.1f} GB, {len(count)} topics")
        return f"nothing recorded on {', '.join(missing)}" if missing else ""

    # one drive

    def wait_until(self, true, text, seconds: float) -> bool:
        """Shows a changing text until something is true."""
        end, shown = time.monotonic() + seconds, ""
        while time.monotonic() < end:
            if true():
                print()
                return True
            now = text()
            if now != shown:
                print(f"\r    {now:<76}", end="", flush=True)
                shown = now
            if self.eye and not self.eye.runs or "has ended" in now:
                print(f"\n    the network has ended, look at eye.log and network_{self.network}.log in {self.log}")
                return False
            time.sleep(0.1)
        print()
        return False

    def ready(self) -> bool:
        n, now = self.node, time.monotonic()
        fresh = now - n.alive_at < 0.5 and now - n.guard_at < 0.5
        return fresh and bool(n.alive.get("fine")) and set(n.guard.get("reasons", ["x"])) <= {"button", "button again"}

    def drive(self, row: dict) -> None:
        """One drive from the start to its line in results.csv."""
        n, run = self.node, f"{row['run']}-{row['attempt']}"
        folder = self.log / run
        folder.mkdir(parents=True, exist_ok=True)
        row = dict(row, clock=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), folder=str(folder), settings=self.settings.fingerprint)
        for name in ("robot.yaml", "networks.yaml"):
            (folder / name).write_text(config_file(name).read_text())
        self.start_network(row["network"])
        if not self.wait_until(lambda: n.alive.get("loaded") and n.alive.get("net") == row["network"],
                               lambda: "loading the network ... " + str(n.alive.get("text", "")), LONGEST_LOADING):  # fmt: skip
            print("    The network is not there. Nothing was driven, this drive stays on the list.")
            return
        lines = n.checker.sensors() + n.checker.programs() + [n.checker.disk(rate=self.sites["record"]["megabytes_per_second"])]
        bad = [line for line in lines if not line.fine]
        if bad:
            print("\n".join(f"    {line}" for line in bad))
            if not ask_yes("    Go on in spite of this?", self.read):
                return
        self.drives.begin(row)
        self.start_bag(folder)
        n.notes, n.reached = [], 0.0
        n.send_order(row)
        print("    Now nobody touches the robot for a few seconds.")
        if not self.wait_until(self.ready, lambda: str(n.alive.get("text", "")) + " | " + str(n.guard.get("text", "")), 40):
            print(f"    Not ready: {n.alive.get('text')} | {n.guard.get('text')}")
            n.send_order(None)
            self.end_bag(folder)
            n.notes = None
            self.drives.end()
            return
        if n.alive.get("test"):
            print(f"\n    TEST: `{n.alive['test']}` stands in for the network. This drive says nothing about it.")
        print("\n    READY. HOLD THE BUTTON to drive. Letting go stops the robot at once.")
        print("    Press Enter HERE when the drive is over: it has arrived, it does not get on, or you took over for good.")
        self.watch()
        n.send_order(None)
        facts = self.facts(n.notes or [], row)
        n.notes = None
        missing = self.end_bag(folder)
        if missing:
            print(f"    CHECK: {missing}")
        self.finish(row, facts)

    def watch(self) -> None:
        """Shows how it goes until somebody presses Enter."""
        done = threading.Event()

        def wait() -> None:
            self.read("")
            done.set()

        threading.Thread(target=wait, daemon=True).start()
        while not done.wait(0.25):
            g, a, p = self.node.guard, self.node.alive, self.node.plan
            text = "DRIVES " if g.get("passes") else "STANDS: " + g.get("text", "guard is silent")
            if time.monotonic() - self.node.guard_at > 1:
                text = "THE GUARD IS SILENT"
            print(f"\r    {text:<44} {p.get('state', ''):<9} point {p.get('point', 0)} of {p.get('points', 0)} {p.get('reached', 0):3.0f} % "
                  f"{g.get('time_left') or 0:4.0f} s left {a.get('seconds', {}).get('network', 0):.2f} s ", end="", flush=True)  # fmt: skip
        print()

    def facts(self, notes: list, row: dict) -> dict:
        """What the programs have seen of the drive."""
        guard = [(t, s) for t, k, s in notes if k == "guard" and s.get("run")]
        eye = [s for _, k, s in notes if k == "eye"]
        first = next((t for t, s in guard if s["passes"]), None)
        last = max((t for t, s in guard if s["passes"]), default=None)
        stops = [b["reason"] for (_, a), (_, b) in zip(guard[:-1], guard[1:]) if a["passes"] and not b["passes"]]
        own = Counter(r for r in stops if r != "button")
        goal = np.array(read_points(row["points"])[-1])
        places = np.array([[s["ahead"], s["left"]] for _, s in guard]).reshape(-1, 2)
        rest = np.hypot(*(goal - places).T) if len(places) else np.array([np.hypot(*goal)])
        stood = sum(b - a for (a, s), (b, _) in zip(guard[:-1], guard[1:]) if first and first <= a < last and not s["passes"])
        seconds = [s["seconds"]["network"] for s in eye if s.get("seconds", {}).get("network")]
        sinkage = [s["sinkage"] for s in eye if s.get("sinkage") is not None and s.get("way", 0) > 3]
        return dict(
            planner_end=self.node.plan.get("state", ""),
            reached_percent=100.0 if self.node.plan.get("state") == "arrived" else round(self.node.reached, 1),
            driving_s=round(last - first, 1) if first else 0.0,  # from the first to the last motion
            standing_s=round(stood, 1),  # of that, the robot stood because the guard or the person had stopped it
            way_m=max((s.get("way", 0) for s in eye), default=0.0),
            own_to_goal_m=round(float(rest[-1]), 2),
            guard_stops=sum(own.values()),
            guard_reasons=" + ".join(f"{v} x {k}" for k, v in own.items()),
            button_released=sum(r == "button" for r in stops),
            largest_tilt=max((max(abs(s["roll"]), abs(s["pitch"])) for _, s in guard), default=0.0),
            foretold_sinkage_cm=round(100 * float(np.median(sinkage)), 1) if sinkage and row["network"] == "treadmap" else "",
            network_s=round(float(np.median(seconds)), 3) if seconds else "",
            key_images=max((s.get("keys", 0) for s in eye), default=0),
            **real_time(notes, first, last),
        )

    def finish(self, row: dict, facts: dict) -> None:
        """Questions and the line in the table. The facts are kept first, in case the program stops at the questions."""
        self.drives.begin(dict(row, facts=facts))
        after = self.drives.next_after(row, self.site)
        if after and after["network"] != self.network:  # the next network loads while the persons answer
            self.start_network(after["network"])
        answers = questions(facts, self.read, self.settings.planner.counts_as_arrived)
        self.drives.add(dict(row, **facts, **answers))
        self.drives.end()
        print(f"    written to {self.drives.result_file}")

    # all day

    def left_over(self) -> None:
        """The program was stopped in the middle of a drive."""
        row = self.drives.running
        if not row:
            return
        self.node.send_order(None)
        print(f"\nThe program was stopped during drive {row['run']} ({NAMES.get(row['network'], row['network'])}, {row['clock']}).")
        if ask_yes("Was the robot already driving in this drive?", self.read):
            facts = row.pop("facts", None) or dict.fromkeys(("planner_end", "reached_percent", "driving_s", "largest_tilt", "guard_stops", "guard_reasons"), "")  # fmt: skip
            self.finish(row, facts)
        else:
            self.drives.end()

    def progress(self) -> None:
        done, plan = self.drives.done(), self.drives.plan
        print(f"\n{'':14}" + "".join(f"{NAMES[n]:>13}" for n in NAMES))
        for site in self.sites["sites"]:
            row = [f"{sum(r['run'] in done for r in plan if r['site'] == site and r['network'] == n)} of "
                   f"{sum(r['site'] == site and r['network'] == n for r in plan)}" for n in NAMES]  # fmt: skip
            print(f"{site + (' <' if site == self.site else ''):<14}" + "".join(f"{q:>13}" for q in row))

    def day(self) -> None:
        """Goes through the list of one site."""
        self.left_over()
        while True:
            self.progress()
            row = self.drives.next(self.site)
            if row is None:
                print(f"\nAll drives of {self.site} are done.")
                return
            row = dict(row, attempt=self.drives.attempts(row["run"]) + 1)
            points = read_points(row["points"])
            self.node.checker.look_for_satellites()
            print(f"\nNEXT DRIVE  {row['run']}{'' if row['attempt'] == 1 else ', attempt ' + str(row['attempt'])}")
            print(f"    network     {NAMES[row['network']]}")
            print(f"    route       {row['route']} from the one start mark of {row['site']} ({self.sites['sites'][row['site']]['name']})")
            print(f"    goal flag   {points[-1][0]:.1f} m ahead of the start, {abs(points[-1][1]):.1f} m to the "
                  f"{'left' if points[-1][1] >= 0 else 'right'}, {len(points)} point{'s' * (len(points) > 1)}, {length_of(points):.0f} m in all")  # fmt: skip
            self.start_network(row["network"])
            print("Put the robot on the start mark, both tracks on their marks, so that it looks in the same direction every time.\n"
                  "On soft ground a little to the side, on fresh ground, and move the goal flag to the same side.")
            a = ask("Enter = start, c = look at everything, q = end for today:", self.read).lower()
            if a == "q":
                return
            if a == "c":
                c = self.node.checker
                print("\n".join(map(str, c.sensors() + c.programs() + [c.disk()] + c.networks(NAMES) + c.satellite())))
                continue
            self.drive(row)

    def end(self) -> None:
        self.node.send_order(None)
        time.sleep(0.2)
        for p in (self.satellites, self.bag):
            if p:
                p.end(wait=30)
        self.end_network()
        self.executor.shutdown()
        self.node.destroy_node()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true", help="make the list of drives, once before the first day")
    parser.add_argument("--site", help="name of the site, otherwise the program asks")
    parser.add_argument("--no-recording", action="store_true", help="only for tests")
    args = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    drives = Drives()
    if args.plan:
        rows = drives.make(config_file("sites.yaml"))
        print(f"{len(rows)} drives are written to {drives.plan_file}")
        return
    if not drives.plan:
        sys.exit("There is no list of drives. Fill in config/sites.yaml, then: ros2 run treadmap_robot drives --plan")
    sites = list(dict.fromkeys(r["site"] for r in drives.plan))
    site = args.site
    while site not in sites:
        site = ask(f"Which site today? ({', '.join(sites)})")
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    manager = Manager(site, not args.no_recording)
    try:
        manager.day()
    except (KeyboardInterrupt, EOFError):
        print("\nclosed. The next start goes on from here.")
    finally:
        manager.end()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
