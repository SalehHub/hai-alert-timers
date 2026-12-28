"""Two exploratory alternatives for repeated and coincident alerts. Only saved flags are needed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.flags import inputs
from study.paths import OUT, RECORDS
from study.summarize import save


def first_appearances(ticks, flags, gap):
    """Keep each source's first appearance within each episode of the union."""
    episode = np.cumsum(np.diff(ticks, prepend=-1 - gap) > gap)
    new = np.zeros_like(flags)
    for key in SEPARATE:
        rows = np.flatnonzero(flags & key)
        first = rows[np.diff(episode[rows], prepend=0) > 0]
        new[first] |= key
    return new


def policies(f, gap):
    t = np.flatnonzero(f)
    active = f[t]
    shared, sc = replay(t, active, SHARED, gap, "quiet")
    individual, ic = replay(t, active, SEPARATE, gap, "quiet")
    new = first_appearances(t, active, gap)
    return t, {
        "shared": (shared, sc),
        "first": (new, new > 0),
        "combined": (individual, individual > 0),
        "separate": (individual, ic),
    }


def evaluate(dest):
    data = pd.read_csv(RECORDS / "events.csv", dtype={"targets": str, "release": str})
    files, events = [], []
    for rel, key, model, q, ordered, warm, f in inputs():
        if q != 9990:
            continue
        bat = rel == "BAT"
        gap = 6 if bat else 300
        t, versions = policies(f, gap)
        outside = np.ones(len(t), dtype=bool)
        records = list(data[data.file == key].itertuples(index=False))
        for ev in records:
            outside &= (t < ev.begin) | (t >= ev.stop)
        for name, (trig, count) in versions.items():
            prefix = [rel, key, model, ordered, name]
            nhit = 0
            for ev in records:
                target = 15 if bat else sum(1 << (int(s) - 1) for s in ev.targets)
                stop = ev.stop if bat else min(ev.stop, ev.begin + 60)
                a, b = np.searchsorted(t, [ev.begin, stop])
                loc = np.flatnonzero(trig[a:b] & target)
                dt = t[a + loc[0]] - ev.begin if len(loc) else -1
                events.append(prefix + [ev.event, dt])
                nhit += int(dt >= 0)
            files.append(prefix + [len(records), nhit, count[outside].sum(), count.sum()])
    fields = ["release", "file", "model", "ordered", "scheme"]
    table = pd.DataFrame(files, columns=fields + ["n", "hit", "outside", "total"])
    details = pd.DataFrame(events, columns=fields + ["event", "delay"])
    save(table, "alternatives", dest)
    save(details, "alternatives_events", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "diagnostics")
    directory = ap.parse_args().out
    directory.mkdir(parents=True, exist_ok=True)
    evaluate(directory)
