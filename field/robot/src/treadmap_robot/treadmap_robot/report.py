"""After every day: what has been reached, with intervals, for every network and site, and what is still missing.

    ros2 run treadmap_robot report            prints the tables and writes report_<date>.md beside results.csv

Counts are given as they are, with the 95 % interval after Wilson. Differences compare drives on the same route, their
interval comes from 10,000 draws of lines. Only drives that count are used. Nothing is left out silently: drives that do not
count are listed with their reason.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from .drives import Drives, write_safely

NAMES = dict(treadmap="TreadMap", pi3x="Pi3X", mapanything="MapAnything")


def number(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def wilson(k: int, n: int) -> tuple[float, float]:
    """95 % interval of a share, percent."""
    if not n:
        return 0.0, 100.0
    z, p = 1.96, k / n
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * max(0.0, (middle - half) / (1 + z * z / n)), 100 * min(1.0, (middle + half) / (1 + z * z / n))


def draws(values: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95 % interval of a mean, from 10,000 draws."""
    if len(values) < 2:
        return math.nan, math.nan
    dice = np.random.default_rng(seed)
    means = values[dice.integers(0, len(values), (10000, len(values)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    wide = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "| " + " | ".join(str(q).ljust(w) for q, w in zip(r, wide)) + " |"  # noqa: E731
    return [line(head), "|" + "|".join("-" * (w + 2) for w in wide) + "|", *map(line, rows), ""]


def of_all(rows: list[dict], true) -> str:
    """Counts such as 8 of 9."""
    return f"{sum(bool(true(r)) for r in rows)} of {len(rows)}" if rows else "-"


def reached(r: dict) -> float:
    """Share of the way to the goal that was reached, by the own path of the robot, percent."""
    return number(r["reached_percent"])


def spread(values, digits: int = 0) -> str:
    """Mean and range."""
    v = np.array([q for q in values if math.isfinite(q)])
    return "-" if not len(v) else f"{v.mean():.{digits}f} ({v.min():.{digits}f} to {v.max():.{digits}f})"


def report(drives: Drives) -> str:
    plan, results = drives.plan, drives.results
    where = {r["run"]: r for r in plan}
    good = {r["run"]: dict(where.get(r["run"], {}), **r) for r in results if r["counts"] == "yes"}  # the last one counts
    rows, bad = list(good.values()), [r for r in results if r["counts"] != "yes"]
    sites, networks = list(dict.fromkeys(r["site"] for r in plan)), list(dict.fromkeys(r["network"] for r in plan))
    of = lambda n=None, s=None: [r for r in rows if n in (None, r["network"]) and s in (None, r["site"])]  # noqa: E731
    out = [f"# Field drives, {datetime.now():%d %B %Y, %H:%M}", "",
           f"{len(rows)} of {len(plan)} drives are done. {len(bad)} drives do not count.", ""]  # fmt: skip

    out += ["## Arrived by itself", ""]
    body = []
    for n in networks:
        k, m_ = sum(r["arrived"] == "yes" for r in of(n)), len(of(n))
        low, high = wilson(k, m_)
        body.append([NAMES.get(n, n), *[of_all(of(n, s), lambda r: r["arrived"] == "yes") for s in sites],
                     of_all(of(n), lambda r: r["arrived"] == "yes"), f"{low:.0f} to {high:.0f} %" if m_ else "-"])  # fmt: skip
    out += table(["network", *sites, "all", "95 % interval"], body)

    out += ["## Way to the goal that was reached, %, mean (smallest to largest)", ""]
    out += table(["network", *sites, "all"], [[NAMES.get(n, n), *[spread(map(reached, of(n, s))) for s in [*sites, None]]] for n in networks])

    out += ["## Every drive writes these by itself, mean (smallest to largest)", ""]
    body = []
    for n in networks:
        q, a = of(n), [r for r in of(n) if r["arrived"] == "yes"]
        body.append([NAMES.get(n, n), len(q), spread([number(r["guard_stops"]) for r in q], 1), spread([number(r["driving_s"]) for r in a]),
                     spread([number(r["standing_s"]) for r in q]), spread([number(r["largest_tilt"]) for r in q]),
                     spread([number(r["foretold_sinkage_cm"]) for r in q], 1), spread([number(r["network_s"]) for r in q], 2)])  # fmt: skip
    out += table(["network", "drives", "stops by the guard", "time if arrived, s", "of it standing, s", "largest tilt, degrees",
                  "foretold sinkage, cm", "computing, s"], body)  # fmt: skip

    out += ["## Real time, mean over the drives (smallest to largest)", ""]
    numbers = lambda q, key: [number(r.get(key)) for r in q]  # noqa: E731
    head = ["network", "image to decision, s", "95 of 100 images, s", "images used per s", "waited for the network, %", "load of the card, %",
            "memory, GB", "power, W"]  # fmt: skip
    out += table(head, [[NAMES.get(n, n), spread(numbers(of(n), "delay_s"), 2), spread(numbers(of(n), "delay_95_s"), 2),
                         spread(numbers(of(n), "images_per_s"), 2), spread(numbers(of(n), "waited_percent")), spread(numbers(of(n), "gpu_percent")),
                         spread([v / 1000 for v in numbers(of(n), "gpu_memory_mb")], 1), spread(numbers(of(n), "power_w"))] for n in networks])  # fmt: skip
    out += ["Load, memory and power are those of the whole computer, as nvidia-smi or tegrastats give them.", ""]

    out += ["## What the persons say", ""]
    body = []
    for n in networks:
        q = of(n)
        body.append([NAMES.get(n, n), of_all(q, lambda r: number(r["hits"]) > 0), of_all(q, lambda r: r["stuck"] == "yes"),
                     of_all(q, lambda r: number(r["taken_over"]) > 0), spread([number(r["to_goal_m"]) for r in q], 1),
                     spread([number(r["sinkage_cm"]) for r in q], 1)])  # fmt: skip
    out += table(["network", "drives with a hit", "stuck", "taken over", "metres to the flag at the end", "measured sinkage, cm"], body)

    out += ["## TreadMap minus the others on the same route", ""]
    blocks = defaultdict(dict)
    for r in rows:
        blocks[r["site"], r["block"]][r["network"]] = r
    body = []
    for n in networks:
        both = [b for b in blocks.values() if n in b and "treadmap" in b]
        if n == "treadmap" or not both:
            continue
        d = np.array([reached(b["treadmap"]) - reached(b[n]) for b in both])
        d = d[np.isfinite(d)]
        yes = lambda r: r["arrived"] == "yes"  # noqa: E731
        low, high = draws(d)
        body.append([NAMES.get(n, n), len(both), f"{sum(yes(b['treadmap']) and not yes(b[n]) for b in both)}",
                     f"{sum(yes(b[n]) and not yes(b['treadmap']) for b in both)}",
                     (f"{d.mean():+.0f} points" + (f" [{low:+.0f}, {high:+.0f}]" if len(d) > 1 else "")) if len(d) else "-"])  # fmt: skip
    head = ["against", "routes", "only TreadMap arrived", "only the other arrived", "way reached, 95 % interval"]
    out += table(head, body) if body else ["No pairs yet.", ""]

    out += ["## Why the guard has stopped, all networks", ""]
    why = Counter()
    for r in rows:
        for part in filter(None, r["guard_reasons"].split(" + ")):
            count, _, reason = part.partition(" x ")
            why[reason] += int(count)
    out += [f"- {reason}: {count} times" for reason, count in why.most_common()] or ["- never"]
    out += ["", "## What is missing", ""]
    left = Counter((r["site"], r["network"]) for r in plan if r["run"] not in good)
    out += table(["network", *sites], [[NAMES.get(n, n), *[left[s, n] or "done" for s in sites]] for n in networks])
    for r in rows:
        gaps = [k for k in ("arrived", "hits", "stuck", "taken_over", "to_goal_m", "sinkage_cm") if not r[k]]
        if gaps:
            out.append(f"- {r['run']}: no entry for {', '.join(gaps)}")
        if r["arrived"] == "yes" and number(r["taken_over"]) > 0:
            out.append(f"- {r['run']}: arrived by itself, but {r['taken_over']} times taken over. Which one is right?")
        if r["planner_end"] != "arrived" and r["arrived"] == "yes":
            out.append(f"- {r['run']}: the person says arrived, the planner says `{r['planner_end']}`")
        if r["arrived"] != "yes" and r["planner_end"] == "arrived":
            out.append(f"- {r['run']}: the planner believed to be there, the person says no ({r['to_goal_m']} m from the flag)")
    prints = Counter(r["settings"] for r in rows)
    if len(prints) > 1:
        out.append(f"- CAREFUL: the settings were changed between drives: {dict(prints)}")
    if bad:
        out += ["", "## Drives that do not count", "", *[f"- {r['clock']} {r['run']} attempt {r['attempt']}, {NAMES.get(r['network'], r['network'])}: {r['why_not']}" for r in bad]]  # fmt: skip
    remarks = [r for r in rows if r["remark"]]
    if remarks:
        out += ["", "## Remarks", "", *[f"- {r['run']} {NAMES.get(r['network'], r['network'])}: {r['remark']}" for r in remarks]]
    return "\n".join(out) + "\n"


def main() -> None:
    drives = Drives()
    if not drives.plan:
        raise SystemExit("There is no list of drives yet.")
    text = report(drives)
    file = drives.folder / f"report_{datetime.now():%Y-%m-%d}.md"
    write_safely(file, text)
    print(text)
    print(f"written to {file}")


if __name__ == "__main__":
    main()
