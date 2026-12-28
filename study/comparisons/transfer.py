"""Exploratory total-traffic comparisons and history of affected warnings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.comparisons.diagnostics import MAXG, curves, topcurve
from study.flags import inputs
from study.paths import OUT, RECORDS
from study.summarize import save


def choose_shared(flags):
    """Use no annotations. Compare all messages, counting concurrent keys separately."""
    t = np.flatnonzero(flags)
    gaps = np.diff(t, prepend=-1 - MAXG)
    traffic = topcurve(gaps)
    n = 0
    for key in SEPARATE:
        source = np.flatnonzero(flags & key)
        n += np.count_nonzero(np.diff(source, prepend=-301) > 300)
    g = int(np.flatnonzero(traffic <= n)[0])
    return g, traffic[g], n


def deliver(flags, part, gap, events):
    t = np.flatnonzero(flags)
    msg, count = replay(t, flags[t], part, gap, "quiet")
    trigger = np.zeros_like(flags)
    trigger[t] = msg
    outside = np.ones(len(t), bool)
    hits = []
    for evt in events:
        outside &= (t < evt.begin) | (t >= evt.stop)
        window = trigger[evt.begin : min(evt.stop, evt.begin + 60)]
        hits.append(bool(np.any(window & evt.mask)))
    return trigger, int(count.sum()), int(count[outside].sum()), np.array(hits)


def histories(flags, key, events, shared, sep):
    for ev in events:
        a, b = ev.begin, min(ev.stop, ev.begin + 60)
        if (shared[a:b] & ev.mask).any() or not (sep[a:b] & ev.mask).any():
            continue
        i = a + np.flatnonzero(sep[a:b] & ev.mask)[0]
        prev = np.flatnonzero(flags[:i])[-1]
        recent = shared[max(0, a - 300) : a]
        yield [
            key,
            ev.event,
            int(ev.mask),
            i - a,
            prev - a,
            int(flags[prev]),
            int(bool(flags[prev] & ev.mask)),
            int(bool(recent.any())),
            int(bool((recent & ev.mask).any())),
            int(bool(shared[a:b].any())),
        ]


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(RECORDS / "events.csv", dtype={"targets": str, "release": str})
    d = d[d.release != "BAT"].copy()
    d["mask"] = d.targets.map(lambda s: sum(2 ** (int(c) - 1) for c in s))
    last, totals, transfer, history = {}, {}, [], []
    for rel, key, model, q, ordered, warm, f in inputs():
        if rel == "BAT" or model != "ridge" or q != 9990:
            continue
        ev = list(d[d.file == key].itertuples(index=False))
        p, pt, po, ph = deliver(f, SEPARATE, 300, ev)
        s, st, so, sh = deliver(f, SHARED, 300, ev)
        for scope in ["all"] + (["without_2007"] if rel != "20.07" else []):
            for part, name in ((SHARED, "shared"), (SEPARATE, "separate")):
                curve, _ = curves(f, ev, part)
                totals.setdefault((ordered, scope, name), np.zeros_like(curve))[:] += curve
        if not ordered:
            history.extend(histories(f, key, ev, s, p))
        group = (rel, ordered)
        if group in last:
            previous, pg, ps, pp, stop = last[group]
            _, ht, ho, hh = deliver(f, SHARED, pg, ev)
            transfer.append(
                [
                    rel,
                    ordered,
                    key,
                    previous,
                    pg,
                    ps,
                    pp,
                    len(ev),
                    sh.sum(),
                    hh.sum(),
                    ph.sum(),
                    (ph & ~hh).sum(),
                    (hh & ~ph).sum(),
                    st,
                    ht,
                    pt,
                    so,
                    ho,
                    po,
                ]
            )
        last[group] = (key, *choose_shared(f), ev[-1].last)
    pooled = []
    for (ordered, scope, name), series in totals.items():
        cap = totals[ordered, scope, "separate"][300, 2]
        g = int(np.flatnonzero(series[:, 2] <= cap)[0])
        pooled.append([ordered, scope, cap, name, g, *series[g]])
    ft = pd.DataFrame(
        transfer,
        columns=[
            "release",
            "ordered",
            "file",
            "previous",
            "gap",
            "prev_shared",
            "prev_sep",
            "n",
            "baseline",
            "shared",
            "separate",
            "gain",
            "loss",
            "base_total",
            "site_total",
            "proc_total",
            "base_out",
            "site_out",
            "proc_out",
        ],
    )
    ct = pd.DataFrame(
        pooled, columns=["ordered", "scope", "cap", "scheme", "gap", "hit", "outside", "total"]
    )
    ht = pd.DataFrame(
        history,
        columns=[
            "file",
            "event",
            "target_bits",
            "offset",
            "previous_offset",
            "previous_bits",
            "previous_target",
            "recent_shared",
            "recent_target",
            "any_shared",
        ],
    )
    save(ft, "transfer", dest)
    save(ct, "total_matched", dest)
    save(ht, "history", dest)
    print(ft.groupby("ordered").sum(numeric_only=True).iloc[:, 3:].to_string())
    print(ct.to_string(index=False))
    print(ht.iloc[:, -4:].sum().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "diagnostics")
    main(ap.parse_args().out)
