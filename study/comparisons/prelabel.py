"""Compare notifications before a HAI label with nearby windows and recorded channel changes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.comparisons.endpoints import DEST, truth
from study.evaluate import digits
from study.flags import inputs
from study.paths import CACHE
from study.prepare import read_recording
from study.summarize import save

WIDTHS = (1, 3, 5, 10, 30, 60)
GUARD = 300
RADIUS = 3600
SCALE = 100_000


def measurement_units(x):
    """Recover the 0.00001 units of the two 21.03 recordings."""
    values = np.rint(x * SCALE)
    if np.max(np.abs(values)) >= 2**51 or not np.array_equal(values / SCALE, x):
        raise ValueError("Expected measurement precision of 0.00001 in HAI 21.03.")
    return values.astype(np.int64)


def nearby(onset, width, warm, length, runs):
    """Allow the endpoint of each half-open comparison window to vary by at most one hour."""
    first = max(warm + GUARD + width, onset - RADIUS)
    last = min(length - GUARD, onset + RADIUS)
    ends = np.arange(first, last + 1)
    for r in runs:
        ends = ends[(ends + GUARD <= r.begin) | (ends - width - GUARD >= r.stop)]
    return ends


def channel_steps(x, groups, names, spans, event, triggers, offset):
    """Measure changes on every channel of a target process named by a shared message before its label."""
    a = event.begin
    start = a - 606
    steps = np.abs(np.diff(measurement_units(x[start : a + 1]), axis=0))
    history = steps[:600].max(axis=0)
    before, at = steps[600:-1], steps[-1]
    for j, group in enumerate(groups):
        if not triggers & (1 << (int(group) - 1)):
            continue
        exceeds = np.flatnonzero(before[:, j] > history[j])
        yield [
            event.release,
            event.file,
            event.event,
            int(group),
            names[j],
            offset,
            int(spans[start:a].sum()),
            history[j] / SCALE,
            before[:, j].max() / SCALE,
            at[j] / SCALE,
            int(history[j] == 0),
            int(bool(exceeds.size)),
            int(exceeds[0]) - 5 if exceeds.size else "",
            int(at[j] > history[j]),
        ]


def reference_steps(x, groups, triggers, spans, warm, ends, observed, exact):
    """Count changed channels for the same triggering processes at nearby endpoints.

    For endpoint s, take 606 measurements up to s-1. Of their 605
    differences, the first 600 are the baseline and the last five the
    matched window. Never carry measurements across file boundaries.
    """
    chosen = [bool(triggers & (1 << (int(i) - 1))) for i in groups]
    ends = ends[ends >= warm + 606]
    start = ends[0] - 606
    measurements = x[start : ends[-1], chosen]
    if exact:
        measurements = measurement_units(measurements)
    delta = pd.DataFrame(np.abs(np.diff(measurements, axis=0)))
    prior = delta.rolling(600).max().to_numpy()[ends - start - 7]
    current = delta.rolling(5).max().to_numpy()[ends - start - 2]
    changed = (current > prior).sum(axis=1)
    prefix = np.r_[0, spans.cumsum()]
    clean = (ends >= warm + 606 + GUARD) & (
        prefix[ends + GUARD] == prefix[np.maximum(0, ends - 606 - GUARD)]
    )
    # The usual 300-second guard need not protect the entire prior history.
    # Retain both sets so this extra restriction can be checked directly.
    for width, keep in [(5, np.ones(len(ends), bool)), (606, clean)]:
        counts = changed[keep]
        yield [width, len(counts), np.count_nonzero(counts), np.count_nonzero(counts >= observed)]


def run(raw, cache):
    events = truth()
    rows, channels, references = [], [], []
    for release, key, model, q, ordered, warm, f in inputs():
        if release == "BAT" or model != "ridge" or q != 9990 or ordered:
            continue
        cases = list(events[events.file == key].itertuples(index=False))
        spans = np.zeros(len(f), dtype=bool)
        for r in cases:
            spans[r.begin : r.stop] = True
        ticks = np.flatnonzero(f)
        y, _ = replay(ticks, f[ticks], SHARED, 300, "quiet")
        z, _ = replay(ticks, f[ticks], SEPARATE, 300, "quiet")
        loaded = False
        for r in cases:
            a = r.begin
            shared, separate = [ticks[(mask & r.mask) > 0] for mask in (y, z)]
            for width in WIDTHS:
                controls = nearby(a, width, warm, len(f), cases)
                counts = []
                hits = []
                for seq in (shared, separate):
                    present = (seq >= a - width) & (seq < a)
                    hits.append(int(present.any()))
                    count = (seq.searchsorted(controls) > seq.searchsorted(controls - width)).sum()
                    counts.append(int(count))
                rows.append([release, key, r.event, width, *hits, len(controls), *counts])
                if raw and width == 5 and hits[0]:
                    if not loaded:
                        x, groups, names = read_recording(key, cache)
                        loaded = True
                    i = np.flatnonzero((ticks >= a - 5) & (ticks < a) & ((y & r.mask) != 0))
                    triggers = int(y[i[0]]) & r.mask
                    steps = list(
                        channel_steps(x, groups, names, spans, r, triggers, ticks[i[0]] - a)
                    )
                    channels.extend(steps)
                    changed = sum(s[11] for s in steps)
                    for exact in (True, False):
                        units = "decimal" if exact else "float"
                        for ref in reference_steps(
                            x, groups, triggers, spans, warm, controls, changed, exact
                        ):
                            references.append(
                                [
                                    release,
                                    key,
                                    r.event,
                                    digits(triggers),
                                    len(steps),
                                    changed,
                                    units,
                                    *ref,
                                ]
                            )
    columns = "release file event early shared separate windows shared_windows separate_windows"
    d = pd.DataFrame(rows, columns=columns.split())
    save(d, "preceding", DEST)
    if raw:
        columns = (
            "release file event group channel offset earlier_labels baseline_max pre_max at_label "
            "flat change first_change at_change"
        )
        c = pd.DataFrame(channels, columns=columns.split())
        save(c, "steps", DEST)
        columns = (
            "release file event group channels changed units guarded_width windows any_change "
            "at_least_observed"
        )
        ref = pd.DataFrame(references, columns=columns.split())
        save(ref, "reference_steps", DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="Include the channel diagnostic.")
    parser.add_argument("--cache", type=Path, default=CACHE, help="Prepared recording directory.")
    args = parser.parse_args()
    run(args.raw, args.cache)
