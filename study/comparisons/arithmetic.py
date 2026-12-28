"""Explore how averaging and tie handling affect notifications."""

import argparse
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from study.comparisons.endpoints import detector_rows, truth
from study.paths import CACHE, DATA, OUT
from study.prepare import RELEASES, read_recording, runs
from study.score import QUANTILES, exceeds, segments, train_detector


def average(x, method):
    """Never carry a score or a partial window over a file or block boundary."""
    if method == "cumulative":
        sums = np.r_[0.0, np.cumsum(x)]
        return (sums[10:] - sums[:-10]) / 10
    if method == "windows":
        return np.lib.stride_tricks.sliding_window_view(x, 10).mean(axis=1)
    return np.convolve(x, np.ones(10) / 10, mode="valid")


def load(cache, rel, restore):
    meta = pd.read_csv(OUT / "files.csv", dtype={"release": str})
    meta = meta[(meta.release == rel) & (meta.retained > 0)].sort_values("start")
    train, tests = [], {}
    for key in meta.file:
        x, groups, names = read_recording(key, cache)
        if "_train" in key:
            train.append(x)
        else:
            tests[key] = x
    if restore:
        with ZipFile(DATA / "hai.zip") as z:
            frame = pd.read_csv(z.open("hai-20.07/train2.csv"), sep=";")
        clean = np.ones(len(frame), bool)
        for a, b in runs(frame.attack):
            clean[max(a - 300, 0) : b + 300] = False
        for start, stop in runs(clean):
            train.append(frame[list(names)].to_numpy()[start:stop])
    return train, tests, groups


def scores(train, tests, chosen, model):
    n = sum(map(len, train))
    split = (0, 3 * n // 5, 4 * n // 5, n)
    fit, scale, cal = [[a[:, chosen] for a in segments(train, x, y)] for x, y in pairwise(split)]
    full = np.vstack(fit)
    keep = np.ptp(full, axis=0) > 0
    center = full[:, keep].mean(axis=0)
    spread = full[:, keep].std(axis=0)

    def normalize(x):
        return np.ascontiguousarray((x[:, keep] - center) / spread)

    raw, _ = train_detector(
        list(map(normalize, fit)), list(map(normalize, scale)), model, (1, 5, 10, 30), 1
    )
    return [raw(normalize(a)) for a in cal], {
        k: raw(normalize(x[:, chosen])) for k, x in tests.items()
    }


def probe(cache, rel, restore, model, ann):
    train, tests, groups = load(cache, rel, restore)
    settings = [("convolution", "margin"), ("cumulative", "margin")]
    if model == "level":
        settings.extend(
            [("windows", "margin"), ("convolution", "strict"), ("convolution", "inclusive")]
        )
    qlist = QUANTILES if model == "ridge" else (0.999,)
    flags = {
        (round(q * 10000), avg, rule, k): np.zeros(len(x), np.uint8)
        for q in qlist
        for avg, rule in settings
        for k, x in tests.items()
    }
    ties = []
    for j in range(1, 5):
        cal, held = scores(train, tests, groups == j, model)
        for avg, rule in settings:
            ref = np.concatenate([average(a, avg) for a in cal])
            for q, h in zip(qlist, np.quantile(ref, qlist, method="linear")):
                qid = round(q * 10000)
                for k, x in held.items():
                    vals = average(x, avg)
                    active = exceeds(vals, h)
                    if rule == "strict":
                        active = vals > h
                    elif rule == "inclusive":
                        active = vals >= h
                    flags[qid, avg, rule, k][39:] |= active.astype(np.uint8) << (j - 1)
                    ties.append(
                        [
                            k,
                            int(restore),
                            model,
                            qid,
                            avg,
                            rule,
                            j,
                            len(ref),
                            np.count_nonzero(ref == h),
                            np.count_nonzero(exceeds(ref, h)),
                            np.count_nonzero(vals == h),
                            np.count_nonzero(np.abs(vals - h) <= 64 * np.spacing(h)),
                        ]
                    )
    rows = []
    for (qid, avg, rule, k), f in flags.items():
        original = flags[qid, "convolution", "margin", k]
        records = list(ann[ann.file == k].itertuples(index=False))
        row = next(detector_rows(f, records, k, rel, model, qid))
        rows.append(
            [k, int(restore), model, qid, avg, rule, np.count_nonzero(f != original), *row[6:]]
        )
    return rows, ties


def run(cache, dest):
    ann = truth()
    rows, ties = [], []
    for rel in RELEASES:
        if rel == "BAT":
            continue
        for model in ("level", "ridge"):
            for restore in [True, False] if rel == "20.07" and model == "level" else [False]:
                results, diag = probe(cache, rel, restore, model, ann)
                rows.extend(results)
                ties.extend(diag)
                print("Averaging", rel, model, "restored" if restore else "primary", flush=True)
    keys = "file restored model q mean rule "
    cols = "changed n raw shared separate gain loss shared_out separate_out shared_total separate_total"
    report = pd.DataFrame(rows, columns=(keys + cols).split())
    fields = "process calibration calibration_equal calibration_above test_equal test_near"
    detail = pd.DataFrame(ties, columns=(keys + fields).split())
    dest.mkdir(parents=True, exist_ok=True)
    for tab, name in [(report, "averages"), (detail, "ties")]:
        tab.to_csv(dest / f"{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out", type=Path, default=OUT / "arithmetic")
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache, args.out)
