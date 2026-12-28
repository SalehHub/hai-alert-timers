"""Compare onset shifts, activity, quiet periods and training alternatives."""

from __future__ import annotations

import argparse
import zipfile
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.flags import inputs
from study.paths import CACHE, DATA, OUT, RECORDS
from study.prepare import read_recording, runs
from study.score import METHODS, exceeds, segments, train_detector
from study.summarize import save

MAXG = 900
UNITS = np.arange(MAXG + 1)


def topcurve(gaps):
    """For every timer length g, count the gaps strictly larger than g."""
    hist = np.bincount(np.clip(gaps, 0, MAXG + 1), minlength=MAXG + 2)
    return hist.sum() - np.cumsum(hist)[:-1]


def curves(flags, events, part, early=0):
    """Every positive tick can send through the gap just below its backward distance."""
    t = np.flatnonzero(flags)
    active = flags[t]
    outside = np.ones(len(t), bool)
    for r in events:
        outside &= (t < r.begin) | (t >= r.stop)
    burden = np.zeros(MAXG + 1, dtype=int)
    total = np.zeros_like(burden)
    longest = np.zeros(len(events), dtype=int)
    for group in part:
        pick = (active & group) > 0
        times = t[pick]
        gaps = np.diff(times, prepend=-1 - MAXG)
        burden += topcurve(gaps[outside[pick]])
        total += topcurve(gaps)
        marks = active[pick] & group
        for j, r in enumerate(events):
            a, z = np.searchsorted(times, [r.begin - early, min(r.begin + 60, r.stop)])
            ok = marks[a:z] & r.mask
            longest[j] = max(longest[j], gaps[a:z][ok > 0].max(initial=0))
    return np.column_stack([topcurve(longest), burden, total]), longest


def main(dest):
    dest.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(RECORDS / "events.csv", dtype={"targets": str, "release": str})
    d = d[d.release != "BAT"].copy()
    d["mask"] = d.targets.map(lambda s: sum(2 ** (int(c) - 1) for c in s))
    parts = {"shared": SHARED, "separate": SEPARATE}
    allcurves, tol, guard, audit, gapstat = {}, [], [], [], []
    for rel, key, model, q, ordered, warm, flags in inputs():
        if rel == "BAT" or model != "ridge" or ordered or q != 9990:
            continue
        ev = list(d[d.file == key].itertuples(index=False))
        lab = np.zeros(len(flags), bool)
        permitted = np.ones(len(flags), bool)
        permitted[:warm] = False
        for r in ev:
            lab[r.begin : r.stop] = True
            permitted[max(0, r.begin - 300) : r.stop + 300] = False
        t = np.flatnonzero(flags)
        for j in range(4):
            x = (flags & (1 << j)) != 0
            audit.append([rel, key, j + 1, len(x) - warm, int(x.sum()), int((x & ~lab).sum())])
        for name, part in parts.items():
            y, c = replay(t, flags[t], part, 300, "quiet")
            curve, dist = curves(flags, ev, part)
            for scope in [rel, "all", *(["without_2007"] if rel != "20.07" else [])]:
                allcurves.setdefault((scope, name), np.zeros_like(curve))[:] += curve
            guard.append([rel, key, name, permitted.sum(), c[permitted[t]].sum()])
            for i, r in enumerate(ev):
                gapstat.append([rel, key, r.event, name, dist[i]])
                for off in [-60, -30, -10, -5, -1, 0, 3, 10]:
                    begin = r.begin + off
                    end = min(r.stop, r.begin + 60)
                    left, right = np.searchsorted(t, [begin, end])
                    covered = bool(np.any(y[left:right] & r.mask))
                    tol.append([rel, key, r.event, name, off, int(covered)])
    save(
        pd.DataFrame(audit, columns=["release", "file", "group", "scored", "active", "outside"]),
        "occupancy",
        dest,
    )
    save(
        pd.DataFrame(gapstat, columns=["release", "file", "event", "scheme", "clipped_distance"]),
        "distances",
        dest,
    )
    t = pd.DataFrame(tol, columns=["release", "file", "event", "scheme", "offset", "hit"])
    save(t.groupby(["scheme", "offset"], as_index=False).hit.sum(), "start_tolerance", dest)
    save(
        pd.DataFrame(guard, columns=["release", "file", "scheme", "eligible", "outside"]),
        "guard",
        dest,
    )
    rows, matched = [], []
    for (scope, name), a in allcurves.items():
        for g in UNITS:
            rows.append([scope, name, g, *a[g]])
        for ref in parts:
            B = allcurves[scope, ref][300, 1]
            ok = np.flatnonzero(a[:, 1] <= B)
            val = [ok[0], *a[ok[0]]] if len(ok) else [-1, -1, -1, -1]
            matched.append([scope, ref, B, name, *val])
    save(
        pd.DataFrame(
            matched,
            columns=["scope", "budget_from", "budget", "scheme", "gap", "hit", "outside", "total"],
        ),
        "same_ceiling",
        dest,
    )
    pd.DataFrame(rows, columns=["scope", "scheme", "gap", "hit", "outside", "total"]).to_csv(
        dest / "curves.csv",
        index=False,
        lineterminator="\n",
    )
    print("Diagnostics written to", dest)


def extra(dest):
    """Use per-process labels and restore attack-free blocks from the second training file."""
    z = zipfile.ZipFile(DATA / "hai.zip")
    d = pd.read_csv(RECORDS / "events.csv", dtype={"release": str, "targets": str})
    records = []
    for key, part in d[d.release.isin(["20.07", "21.03"])].groupby("file"):
        rel, name = key.split("_")
        df = pd.read_csv(
            z.open(f"hai-{rel}/{name}.csv"),
            sep=";" if rel == "20.07" else ",",
            usecols=["attack", "attack_P1", "attack_P2", "attack_P3"],
        )
        for r in part.itertuples(index=False):
            for x in r.targets:
                spans = runs(df["attack_P" + x].values[r.begin : r.stop])
                for start, end in spans:
                    records.append([key, r.event, x, start, end - r.length])
    save(
        pd.DataFrame(records, columns=["file", "event", "target", "start_delta", "stop_delta"]),
        "native_timing",
        dest,
    )
    df = pd.read_csv(z.open("hai-20.07/train2.csv"), sep=";")
    z.close()
    mask = np.ones(len(df), bool)
    for a, b in runs(df.attack):
        mask[max(0, a - 300) : b + 300] = False
    training, groups, names = read_recording("20.07_train1")
    columns = list(names)
    parts = [df[columns].to_numpy()[a:b] for a, b in runs(mask)]
    test = [np.load(CACHE / f"20.07_test{i}.npy") for i in (1, 2)]
    rows = []
    for spec, method in [
        ("reproduce", "ridge"),
        ("calibrate", "ridge"),
        *(("restore", m) for m in METHODS),
    ]:
        trn = [training] + (parts if spec == "restore" else [])
        n = sum(map(len, trn))
        output = [np.zeros(len(a), np.uint8) for a in test]
        for j in range(1, 5):
            select = groups == j
            cut = [0, 3 * n // 5, 4 * n // 5, n]
            fit, scale, cal = [
                [x[:, select] for x in segments(trn, i, k)] for i, k in pairwise(cut)
            ]
            if spec == "calibrate":
                cal = [x[:, select] for x in parts]
            u = np.vstack(fit)
            keep = np.ptp(u, axis=0) > 0
            mean = u[:, keep].mean(axis=0)
            sd = u[:, keep].std(axis=0)

            def std(x, keep=keep, mean=mean, sd=sd):
                return np.ascontiguousarray((x[:, keep] - mean) / sd)

            pred, _ = train_detector(
                list(map(std, fit)), list(map(std, scale)), method, (1, 5, 10, 30), 10
            )
            h = np.quantile(np.concatenate([pred(std(x)) for x in cal]), 0.999)
            for i, x in enumerate(test):
                out = exceeds(pred(std(x[:, select])), h)
                output[i][39:] |= out.astype(np.uint8) << (j - 1)
        for i, flags in enumerate(output, 1):
            if spec == "calibrate" and i == 1:
                continue
            key = f"20.07_test{i}"
            t = np.flatnonzero(flags)
            rows_for_file = list(d[d.file == key].itertuples(index=False))
            outside = np.ones(len(t), bool)
            for r in rows_for_file:
                outside &= (t < r.begin) | (t >= r.stop)
            for name, part in [("shared", SHARED), ("separate", SEPARATE)]:
                y, c = replay(t, flags[t], part, 300, "quiet")
                hits = early = raw = 0
                for r in rows_for_file:
                    target = sum(2 ** (int(x) - 1) for x in r.targets)
                    j, k = np.searchsorted(t, [r.begin, min(r.begin + 60, r.stop)])
                    hits += int(np.any(y[j:k] & target))
                    raw += int(np.any(flags[t[j:k]] & target))
                    early += int(np.any(y[t.searchsorted(r.begin - 30) : k] & target))
                rows.append(
                    [
                        key,
                        spec,
                        method,
                        name,
                        n,
                        sum(map(len, cal)),
                        len(rows_for_file),
                        raw,
                        hits,
                        early,
                        len(t),
                        int(c[outside].sum()),
                        int(c.sum()),
                    ]
                )
    save(
        pd.DataFrame(
            rows,
            columns=[
                "file",
                "mode",
                "model",
                "scheme",
                "training",
                "calibration",
                "events",
                "raw",
                "hit",
                "early30",
                "active",
                "outside",
                "total",
            ],
        ),
        "train2",
        dest,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "diagnostics")
    ap.add_argument("--raw", action="store_true")
    opt = ap.parse_args()
    main(opt.out)
    if opt.raw:
        extra(opt.out)
