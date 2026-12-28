"""Fit independent source scorers on training data. Never reads the event list."""

from __future__ import annotations

import time
from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from study.flags import SERIES, save_flags
from study.paths import OUT
from study.prepare import RELEASES, read_recording

METHODS = ("ridge", "pca", "level", "forest")
SEED = 20261226
QUANTILES = (0.999, 0.9999, 0.99, 0.95)


def exceeds(values, threshold):
    """Strict exceedance, treating the first 64 floating-point steps above h as ties.

    Repeated measurements can give mathematically equal moving averages that differ
    in their final bits across CPU kernels. Apply the same tie rule to calibration
    counts and held-out scores. Do not change the quantile or any observations.
    """
    h = np.float64(threshold)
    if not np.isfinite(h) or h < 0:
        raise ValueError("Thresholds must be finite and nonnegative.")
    return values - h > 64 * np.spacing(h)


def segments(data, n0, n1):
    """Intersect one part of the training stream with each file separately."""
    start = 0
    result = []
    for a in data:
        stop = start + len(a)
        if n0 < stop and n1 > start:
            result.append(a[max(n0 - start, 0) : min(n1 - start, len(a))])
        start = stop
    return result


def lag_batches(a, lags, size=8192):
    """Keep history from the preceding batch but never from another recording."""
    for j in range(max(lags), len(a), size):
        stop = min(j + size, len(a))
        yield np.column_stack([a[j - k : stop - k] for k in lags]), a[j:stop]


def fit_ridge(train, lags):
    """Centered ridge. Sufficient statistics avoid a large lagged feature matrix."""
    d = train[0].shape[1]
    p = d * len(lags)
    xx, xy = np.zeros((p, p)), np.zeros((p, d))
    sx, sy, n = np.zeros(p), np.zeros(d), 0
    for a in train:
        for x, y in lag_batches(a, lags):
            xx += x.T @ x
            xy += x.T @ y
            sx += x.sum(axis=0)
            sy += y.sum(axis=0)
            n += len(x)
    # Center after accumulating batches. Only the coefficients receive the unit penalty.
    w = np.linalg.solve(xx - np.outer(sx, sx) / n + np.eye(p), xy - np.outer(sx, sy) / n)
    return w, (sy - sx @ w) / n


def projection(fit):
    """Project onto the residual subspace after retaining 95% of the variance, at most d-1 axes."""
    val, vec = np.linalg.eigh(fit.T @ fit)
    cum = np.cumsum(np.maximum(val[::-1], 0.0))
    k = min(len(val) - 1, 1 + np.searchsorted(cum, 0.95 * cum[-1]))
    basis = vec[:, ::-1][:, :k]
    return np.eye(len(val)) - basis @ basis.T, k


def train_detector(fit, scale, method, lags, width):
    """Fit one process. Reserve the second split for the residual scale."""
    # Give every method the same warm-up as the lagged predictor.
    first = max(lags)
    allfit = np.vstack(fit)
    dims, k = allfit.shape[1], -1
    if method == "forest":
        subset = np.linspace(0, len(allfit) - 1, min(len(allfit), 50000), dtype=int)
        model = IsolationForest(n_estimators=100, max_samples=256, random_state=SEED, n_jobs=1)
        model.fit(allfit[subset])

        def raw(x):
            return -model.score_samples(x[first:])
    else:
        if method == "ridge":
            w, intercept = fit_ridge(fit, lags)

            def errors(x):
                return np.vstack(
                    [obs - (design @ w + intercept) for design, obs in lag_batches(x, lags)]
                )
        elif method == "pca":
            resid, k = projection(allfit)

            def errors(x):
                return x[first:] @ resid
        elif method == "level":

            def errors(x):
                return x[first:]
        else:
            raise ValueError(method)
        sums = np.zeros(dims)
        n = 0
        for v in scale:
            e = errors(v)
            sums += np.einsum("ij,ij->j", e, e)
            n += len(e)
        denom = np.maximum(np.sqrt(sums / n), 1.0e-6)

        def raw(x):
            return np.max(np.abs(errors(x)) / denom, axis=1)

    def predict(x):
        return np.convolve(raw(x), np.ones(width) / width, mode="valid")

    return predict, k


def read_arrays(keys):
    result = {}
    for key in keys:
        result[key], groups, _ = read_recording(key)
    return result, groups


def one_release(release, ordered, outdir):
    bat = release == "BAT"
    methods = ("ridge",) if ordered else METHODS
    lags, width = ((1, 2, 6, 24), 1) if bat else ((1, 5, 10, 30), 10)
    warm = max(lags) + width - 1
    qlist = (0.999, 0.99, 0.95) if bat else QUANTILES
    meta = pd.read_csv(OUT / "files.csv", dtype={"release": str})
    meta = meta[(meta.release == release) & (meta.retained > 0)].copy()
    train = meta[meta.file.str.contains("_train")].sort_values("start")
    test = meta[meta.file.str.contains("_test")].sort_values("start")
    if ordered:
        train = train[train.file.str.endswith("_train1")]
        end = pd.Timestamp(train.end.iloc[0])
        if release == "21.03":
            # The overlap with test3 removes the last 43,201 seconds.
            # The one duplicate at the start of train1 does not affect its end.
            end -= pd.Timedelta(43201, unit="s")
        test = test[pd.to_datetime(test.start) > end]
    x, groups = read_arrays([*train.file, *test.file])
    n = int(train.retained.sum())
    # Training, error scaling and threshold calibration use disjoint rows.
    cuts = [0, n * 3 // 5, n * 4 // 5, n]
    params, flags = [], {}
    for j in range(1, 5):
        t0 = time.monotonic()
        pieces = [x[k][:, groups == j] for k in train.file]
        rawfit = np.vstack(segments(pieces, 0, cuts[1]))
        vary = np.ptp(rawfit, axis=0) > 0
        if not vary.any():
            raise ValueError(f"No varying training channels for group {j} in {release}")
        mean, sd = rawfit[:, vary].mean(axis=0), rawfit[:, vary].std(axis=0)

        def normalize(a, vary=vary, mean=mean, sd=sd):
            return np.ascontiguousarray((a[:, vary] - mean) / sd)

        fit, scale, cal = [
            [normalize(y) for y in segments(pieces, a, b)] for a, b in pairwise(cuts)
        ]
        if min(map(len, fit + scale + cal)) <= warm:
            raise ValueError(f"Training block is too short in {release}")
        held = {key: normalize(x[key][:, groups == j]) for key in test.file}
        del rawfit, pieces
        for method in methods:
            predictor, k = train_detector(fit, scale, method, lags, width)
            ref = np.concatenate([predictor(y) for y in cal])
            if not np.isfinite(ref).all():
                raise ValueError(f"Non-finite calibration score for {method} in {release}")
            thresholds = np.quantile(ref, qlist, method="linear")
            for q, h in zip(qlist, thresholds):
                params.append(
                    [
                        release,
                        int(ordered),
                        method,
                        j,
                        q,
                        h,
                        len(mean),
                        k,
                        cuts[1],
                        cuts[2] - cuts[1],
                        n - cuts[2],
                        len(ref),
                        int(np.sum(exceeds(ref, h))),
                    ]
                )
            for key in test.file:
                vals = predictor(held[key])
                if not np.isfinite(vals).all():
                    raise ValueError(f"Non-finite score for {method} in {key}")
                outkey = f"{key}_{method}"
                for q, h in zip(qlist, thresholds):
                    label = f"{outkey}_{round(q * 10000)}"
                    if label not in flags:
                        flags[label] = np.zeros(len(x[key]), dtype=np.uint8)
                    # Pack simultaneous process flags into one byte per sample.
                    flags[label][warm:] |= exceeds(vals, h).astype(np.uint8) << (j - 1)
            del predictor
        del fit, scale, cal, held
        print(
            f"{release} ordered={ordered} group={j} rows={n} varying={len(mean)} completed in {time.monotonic() - t0:.2f} s",
            flush=True,
        )
    series = save_flags(outdir, release, ordered, warm, flags)
    return series, params


def main():
    folder = OUT / "flags"
    folder.mkdir(exist_ok=True, parents=True)
    series, parameters = [], []
    with threadpool_limits(limits=1):
        for release in RELEASES:
            # BATADAL uses only the benchmark split.
            for ordered in [False] if release == "BAT" else [False, True]:
                rows, fitted = one_release(release, ordered, folder)
                series.extend(rows)
                parameters.extend(fitted)
    fields = (
        "release ordered model group q threshold varying pc fit_n scale_n cal_n cal_valid cal_above"
    )
    pd.DataFrame(series, columns=SERIES).to_csv(
        folder / "series.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(parameters, columns=fields.split()).to_csv(
        OUT / "parameters.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    main()
