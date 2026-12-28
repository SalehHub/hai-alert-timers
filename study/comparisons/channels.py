"""Measure each channel's contribution to the HAI 20.07 scores using the training fit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from study.paths import CACHE, OUT
from study.prepare import read_recording
from study.score import exceeds, fit_ridge, lag_batches
from study.summarize import save

LAGS = [1, 5, 10, 30]
WIDTH = 10


def smooth(values):
    return np.convolve(values, np.ones(WIDTH) / WIDTH, mode="valid")


def run(dest):
    params = pd.read_csv(OUT / "parameters.csv", dtype={"release": str})
    params = params[
        (params.release == "20.07")
        & (params.ordered == 0)
        & (params.model == "ridge")
        & (params.q == 0.999)
    ]
    data, groups, names = read_recording("20.07_train1")
    results = []
    for rec in params.itertuples(index=False):
        use = (groups == rec.group) & (np.ptp(data[: rec.fit_n], axis=0) > 0)
        train = data[: rec.fit_n, use]
        mean, sd = train.mean(axis=0), train.std(axis=0)
        w, b = fit_ridge([np.ascontiguousarray((train - mean) / sd)], LAGS)

        def errors(x, mean=mean, sd=sd, w=w, b=b):
            z = np.ascontiguousarray((x - mean) / sd)
            return np.vstack([np.abs(y - (u @ w + b)) for u, y in lag_batches(z, LAGS)])

        scale = errors(data[rec.fit_n : rec.fit_n + rec.scale_n, use])
        rmse = np.maximum(1e-6, np.sqrt(np.einsum("ij,ij->j", scale, scale) / len(scale)))
        cal = errors(data[-rec.cal_n :, use]) / rmse
        q = np.quantile(smooth(cal.max(axis=1)), 0.999, method="linear")
        for key in ("20.07_test1", "20.07_test2"):
            x = np.load(CACHE / f"{key}.npy")[:, use]
            ratio = errors(x) / rmse
            score = smooth(ratio.max(axis=1))
            active = exceeds(score, q)
            for j, name in enumerate(names[use]):
                alone = smooth(ratio[:, j])
                count = exceeds(alone, q).sum()
                beyond = (x[39:, j] < train[:, j].min()) | (x[39:, j] > train[:, j].max())
                results.append(
                    [
                        key,
                        rec.group,
                        name,
                        len(score),
                        active.sum(),
                        count,
                        beyond.sum(),
                        rmse[j],
                        q,
                        score.min(),
                        alone.min(),
                        np.median(alone),
                    ]
                )
    table = pd.DataFrame(
        results,
        columns=[
            "file",
            "group",
            "channel",
            "n",
            "active",
            "alone",
            "outside_fit",
            "scale",
            "threshold",
            "min_group",
            "min_channel",
            "median_channel",
        ],
    )
    save(table, "channels", dest)
    print(
        table.sort_values(["alone", "min_channel"], ascending=False)
        .groupby(["file", "group"])
        .head(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT / "diagnostics")
    path = parser.parse_args().out
    path.mkdir(exist_ok=True, parents=True)
    run(path)
