"""Measure sensitivity to target and duration choices in the HAI manual."""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from alert_timers import SEPARATE, SHARED, replay
from study.flags import primary_flags
from study.paths import LABELS, OUT, RECORDS


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(records, events, dest):
    grouped = defaultdict(list)
    by_event = {(r["file"], r["event"]): r for r in records}
    for e in events:
        grouped[e["file"]].append((by_event[e["file"], e["event"]], e))
    trialnames = [
        "primary",
        "omit_2204_conflicts",
        "omit_all_conflicts",
        "points_2204",
        "points_all",
        "shorter_later",
    ]
    results = defaultdict(list)
    timelines = primary_flags()
    for filename, entries in grouped.items():
        rel = entries[0][1]["release"]
        flags = timelines[filename]
        active = np.flatnonzero(flags)
        messages = [flags]
        for part in [SHARED, SEPARATE]:
            trigger = np.zeros_like(flags)
            trigger[active] = replay(active, flags[active], part, 300, "quiet")[0]
            messages.append(trigger)
        for r, e in entries:
            start, end = int(e["begin"]), int(e["stop"])
            different = r["points"] not in ("-", e["targets"])
            for trial in trialnames:
                change = different and ("all" in trial or rel == "22.04")
                if trial.startswith("omit") and change:
                    continue
                targets = r["points"] if trial.startswith("points") and change else e["targets"]
                mask = sum(1 << (int(j) - 1) for j in targets)
                limit = end - int(trial == "shorter_later" and rel in ("22.04", "23.05"))
                for horizon, stop in [("60s", min(start + 60, limit)), ("full", limit)]:
                    result = [int(np.any(stream[start:stop] & mask)) for stream in messages]
                    results[trial, horizon].append(result)
    rows = []
    for (trial, horizon), hit in results.items():
        raw, shared, separate = np.sum(hit, axis=0)
        rows.append(
            {
                "trial": trial,
                "horizon": horizon,
                "n": len(hit),
                "raw": raw,
                "shared": shared,
                "separate": separate,
                "gain": separate - shared,
            }
        )
    write(dest, rows)


if __name__ == "__main__":
    events = [r for r in read(RECORDS / "events.csv") if r["release"] != "BAT"]
    sensitivity(read(LABELS / "manual.csv"), events, OUT / "diagnostics/target_choices.csv")
