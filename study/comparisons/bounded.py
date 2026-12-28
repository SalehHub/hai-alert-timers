"""Exploratory sensitivity to a maximum number of active samples in one quiet-period episode."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED
from study.flags import inputs
from study.paths import OUT, RECORDS
from study.summarize import save

LIMITS = (0, 100, 1000, 10000)  # 0 means no count limit


def episode_replay(ticks, values, keys, gap, limit):
    source = np.zeros(len(ticks), dtype=np.uint8)
    count = np.zeros_like(source)
    for key in keys:
        take = np.flatnonzero(values & key)
        new = np.diff(ticks[take], prepend=-gap - 1) > gap
        if limit:
            idx = np.arange(len(take))
            start = np.maximum.accumulate(np.where(new, idx, 0))
            new = ((idx - start) % limit) == 0
        loc = take[new]
        source[loc] |= values[loc] & key
        count[loc] += 1
    return source, count


def evaluate(dest):
    truth = pd.read_csv(RECORDS / "events.csv", dtype={"release": str, "targets": str})
    records = []
    detail = []
    for rel, key, model, q, order, warm, flags in inputs():
        if model != "ridge" or q != 9990 or rel == "BAT":
            continue
        events = list(truth[truth.file.eq(key)].itertuples(index=False))
        t = np.flatnonzero(flags)
        off = np.ones(len(t), dtype=bool)
        for e in events:
            off &= (t < e.begin) | (t >= e.stop)
        for cap in LIMITS:
            (s, c), (p, d) = [
                episode_replay(t, flags[t], part, 300, cap) for part in (SHARED, SEPARATE)
            ]
            hits = []
            for e in events:
                a, b = np.searchsorted(t, [e.begin, min(e.begin + 60, e.stop)])
                mask = sum(1 << (int(k) - 1) for k in e.targets)
                sh, ph = [int(np.any(k[a:b] & mask)) for k in (s, p)]
                hits.append([sh, ph, int(sh < ph), int(sh > ph)])
                detail.append([rel, key, e.event, order, cap, *hits[-1]])
            records.append(
                [
                    rel,
                    key,
                    order,
                    cap,
                    len(events),
                    *np.sum(hits, axis=0),
                    c[off].sum(),
                    d[off].sum(),
                    c.sum(),
                    d.sum(),
                ]
            )
    names = ["site_t", "proc_t", "gain", "loss"]
    f = pd.DataFrame(
        records,
        columns=[
            "release",
            "file",
            "ordered",
            "cap",
            "n",
            *names,
            "site_out",
            "proc_out",
            "site_total",
            "proc_total",
        ],
    )
    z = pd.DataFrame(detail, columns=["release", "file", "event", "ordered", "cap", *names])
    save(f, "bounded", dest)
    save(z, "bounded_events", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "diagnostics")
    dest = ap.parse_args().out
    dest.mkdir(exist_ok=True, parents=True)
    evaluate(dest)
