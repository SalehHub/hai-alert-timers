"""Exploratory comparison when both quiet periods are selected on the preceding file."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.comparisons.diagnostics import MAXG, topcurve
from study.comparisons.endpoints import DEST, timing, truth
from study.flags import inputs
from study.paths import RECORDS

RATES = np.arange(40, 201, dtype=np.int64)
SCHEMES = {"shared": SHARED, "separate": SEPARATE}
EARLY = [0, 5, 30]


class Evaluation(NamedTuple):
    total: int
    outside: int
    hits: list[np.ndarray]


def select(previous, warm, part):
    """Select from preceding flag history alone, with no timestamps from the next file."""
    totals = np.zeros(MAXG + 1, dtype=np.int64)
    for bit in part:
        active = np.flatnonzero(previous & bit)
        totals += topcurve(np.diff(active, prepend=-MAXG - 1))
    seconds = len(previous) - warm
    caps = RATES * seconds // 86400
    # Longer quiet periods can only reduce traffic. Search in ascending
    # order for the shortest period that fits each previous-file budget.
    gaps = np.searchsorted(-totals, -caps)
    return caps, np.where(gaps <= MAXG, gaps, -1), np.r_[totals, -1][gaps]


def evaluate(f, events, part, gap):
    ticks = np.flatnonzero(f)
    flags, count = replay(ticks, f[ticks], part, gap, "quiet")
    outside = np.ones(len(f), dtype=bool)
    for e in events:
        outside[e.begin : e.stop] = False
    hits = [np.isfinite(timing(ticks, flags, ticks, events, 60, early)) for early in EARLY]
    return Evaluation(count.sum(), count[outside[ticks]].sum(), hits)


def run():
    annotations = truth()
    dates = pd.read_csv(RECORDS / "files.csv").set_index("file")
    prior = {}
    rows = []
    for release, file, model, q, ordered, warm, f in inputs():
        if release in ("BAT", "20.07") or model != "ridge" or q != 9990:
            continue
        key = release, ordered
        if key in prior:
            previous, flags, startup = prior[key]
            if dates.loc[previous, "end"] >= dates.loc[file, "start"]:
                raise ValueError(f"Overlapping recordings: {previous} and {file}")
            periods = {s: select(flags, startup, part) for s, part in SCHEMES.items()}
            events = list(annotations[annotations.file == file].itertuples(index=False))
            # Several daily limits can select the same period. Replay it once.
            held = {
                (s, g): evaluate(f, events, SCHEMES[s], g)
                for s, (_, gaps, _) in periods.items()
                for g in np.unique(gaps)
                if g >= 0
            }
            for j, rate in enumerate(RATES):
                base = [
                    release,
                    ordered,
                    previous,
                    file,
                    rate,
                    len(flags) - startup,
                    periods["shared"][0][j],
                    len(events),
                ]
                cols = []
                counts = []
                for scheme, (_, gaps, totals) in periods.items():
                    g = gaps[j]
                    cols.extend([g, totals[j]])
                    counts.append(held.get((scheme, g)))
                shared, separate = counts
                ready = shared is not None and separate is not None
                for i, early in enumerate(EARLY):
                    outcome = []
                    if ready:
                        a, b = shared.hits[i], separate.hits[i]
                        gain, loss = (b & ~a).sum(), (a & ~b).sum()
                        outcome = [
                            a.sum(),
                            b.sum(),
                            gain,
                            loss,
                            shared.total,
                            separate.total,
                            shared.outside,
                            separate.outside,
                        ]
                    rows.append(
                        [*base, *cols, early, int(ready), *(outcome if ready else [None] * 8)]
                    )
        prior[key] = file, f, warm
    keys = (
        "release ordered previous file rate seconds cap n shared_g shared_previous "
        "separate_g separate_previous early feasible shared separate gain loss "
        "shared_total separate_total shared_out separate_out"
    )
    d = pd.DataFrame(rows, columns=keys.split())
    d.to_csv(
        DEST / "paired_rates.csv",
        index=False,
        lineterminator="\n",
        float_format="%.0f",
    )


if __name__ == "__main__":
    run()
