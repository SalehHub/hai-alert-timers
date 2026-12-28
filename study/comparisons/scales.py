"""Explore near-constant channels using the original fits and larger residual floors."""

from itertools import pairwise

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from study.comparisons.endpoints import DEST, detector_rows, truth
from study.paths import OUT
from study.prepare import RELEASES
from study.score import exceeds, fit_ridge, lag_batches, read_arrays, segments
from study.summarize import save

LAGS = (1, 5, 10, 30)
FLOORS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def residuals(fit, scale, cal, held):
    """Return unscaled absolute errors once per split. Preserve all file boundaries."""
    train = np.vstack(fit)
    vary = np.ptp(train, axis=0) > 0
    center = train[:, vary].mean(axis=0)
    spread = train[:, vary].std(axis=0, ddof=0)

    def standard(a):
        return np.ascontiguousarray((a[:, vary] - center) / spread)

    weights, bias = fit_ridge([standard(a) for a in fit], LAGS)

    def errors(a):
        return np.vstack(
            [np.abs(y - (x @ weights + bias)) for x, y in lag_batches(standard(a), LAGS)]
        )

    sums = np.zeros(len(center))
    count = 0
    for block in scale:
        e = errors(block)
        sums += np.einsum("ij,ij->j", e, e)
        count += len(e)
    return np.sqrt(sums / count), [errors(x) for x in cal], {k: errors(v) for k, v in held.items()}


def smooth(err, divisor):
    raw = (err / divisor).max(axis=1)
    return np.convolve(raw, np.full(10, 0.1), mode="valid")


def one_release(rel, ev):
    files = pd.read_csv(OUT / "files.csv", dtype={"release": str})
    meta = files[(files.release == rel) & (files.retained > 0)].sort_values("start")
    train = meta[meta.file.str.contains("_train")]
    test = meta[meta.file.str.contains("_test")]
    values, groups = read_arrays(meta.file)
    n = int(train.retained.sum())
    cuts = (0, 3 * n // 5, 4 * n // 5, n)
    flags = {v: {k: np.zeros(len(values[k]), np.uint8) for k in test.file} for v in FLOORS}
    clipped = {v: 0 for v in FLOORS}
    for j in range(1, 5):
        pieces = [values[k][:, groups == j] for k in train.file]
        split = [segments(pieces, i, k) for i, k in pairwise(cuts)]
        tests = {k: values[k][:, groups == j] for k in test.file}
        rms, ref, held = residuals(*split, tests)
        for floor in FLOORS:
            clipped[floor] += int((rms < floor).sum())
            divisor = np.maximum(floor, rms)
            h = np.quantile(
                np.concatenate([smooth(x, divisor) for x in ref]), 0.999, method="linear"
            )
            for key, err in held.items():
                on = exceeds(smooth(err, divisor), h)
                flags[floor][key][39:] |= on.astype(np.uint8) << (j - 1)
        del rms, ref, held, tests, pieces, split

    for key in test.file:
        original = flags[FLOORS[0]][key]
        records = list(ev[ev.file == key].itertuples(index=False))
        for floor in FLOORS:
            f = flags[floor][key]
            # Just the primary row from the two clocks and two windows.
            row = next(detector_rows(f, records, key, rel, "ridge", 9990))
            yield [
                rel,
                key,
                floor,
                clipped[floor],
                np.count_nonzero(f != original),
                np.count_nonzero(f & 1),
                np.count_nonzero(f & 2),
                *row[6:],
            ]


def run():
    rows = []
    events = truth()
    for rel in RELEASES:
        if rel != "BAT":
            rows.extend(one_release(rel, events))
    cols = "release file floor clipped changed boiler turbine n raw shared separate gain loss site_out proc_out site_total proc_total"
    table = pd.DataFrame(rows, columns=cols.split())
    save(table, "scale_floors", DEST)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
