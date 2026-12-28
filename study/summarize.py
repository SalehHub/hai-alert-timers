"""Compute paired counts and descriptive sensitivity intervals without pooling model repeats."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from study.paths import OUT

INDEX = ["release", "file", "event"]
FACTORS = ["model", "q", "ordered", "gap", "policy"]
MEASURES = [
    "n",
    "raw_any",
    "raw_t",
    "site_any",
    "proc_any",
    "site_t",
    "proc_t",
    "site_all",
    "proc_all",
    "gain",
    "loss",
]
TRAFFIC = [
    "nonattack_ticks",
    "active_outside",
    "active_total",
    "site_out",
    "proc_out",
    "site_total",
    "proc_total",
]


def save(df, name, dest):
    df.to_csv(dest / (name + ".csv"), index=False, lineterminator="\n", float_format="%.10g")


def dataset(where):
    event = pd.read_csv(where / "outcomes.csv", dtype={"release": str})
    counts = pd.read_csv(where / "traffic.csv", dtype={"release": str})
    for m in ("raw", "site", "proc"):
        for tag in ("_any", "_t"):
            x = event[m + tag]
            event[m + tag + "_dt"] = x
            event[m + tag] = (x >= 0).astype(int)
        event[m + "_all"] = ((event[m + "_set"] & event.target) == event.target).astype(int)
    event["n"] = 1
    event["gain"] = ((event.proc_t == 1) & (event.site_t == 0)).astype(int)
    event["loss"] = ((event.proc_t == 0) & (event.site_t == 1)).astype(int)
    return event, counts


def primary(d):
    return d[
        (d.model == "ridge")
        & (d.q == 9990)
        & (d.ordered == 0)
        & (d.gap == 300)
        & (d.policy == "quiet")
    ]


def join_groups(e, c, keys):
    # Aggregate messages once per file before joining them to the two horizons.
    ev = e.groupby(keys + ["horizon"], as_index=False)[MEASURES].sum()
    off = c.groupby(keys, as_index=False)[TRAFFIC].sum()
    res = ev.merge(off, on=keys, validate="many_to_one")
    res["delta_pp"] = 100 * (res.proc_t - res.site_t) / res.n
    scale = 24 if "BAT" in e.release.values else 86400
    for k in ["site", "proc"]:
        res[k + "_perday"] = scale * res[k + "_out"] / res.nonattack_ticks
    return res


def bootstrap(e, c, dest):
    frame = join_groups(e, c, ["release", "file"])
    cols = ["n", "site_t", "proc_t", "nonattack_ticks", "site_out", "proc_out"]
    frame = frame[frame.horizon == "60s"]
    # Resample whole recordings within releases, pairing both timer settings.
    rng = np.random.default_rng(20261226)
    draws = np.zeros((10000, len(cols)), dtype=np.int64)
    for _, v in frame.groupby("release", sort=True):
        a = v.sort_values("file")[cols].to_numpy()
        draws += a[rng.integers(len(a), size=(10000, len(a)))].sum(axis=1)

    def metrics(x):
        n, site, proc, duration, n0, n1 = x.T
        return np.stack(
            [
                100 * site / n,
                100 * proc / n,
                100 * (proc - site) / n,
                86400 * n0 / duration,
                86400 * n1 / duration,
                86400 * (n1 - n0) / duration,
            ],
            axis=-1,
        )

    rows = []
    vec = frame[cols].sum().to_numpy()
    names = ["site_pct", "proc_pct", "diff_pp", "site_perday", "proc_perday", "extra_perday"]
    for label, row in zip(
        ["total", "p025", "p975"],
        [metrics(vec), *np.quantile(metrics(draws), [0.025, 0.975], axis=0)],
    ):
        rows.append([label, *row])
    for rel in sorted(frame.release.unique()):
        rows.append(
            ["without_" + rel, *metrics(frame[frame.release != rel][cols].sum().to_numpy())]
        )
    save(pd.DataFrame(rows, columns=["sample", *names]), "resampling", dest)
    save(frame, "files_primary", dest)


def main(where, dest):
    dest.mkdir(parents=True, exist_ok=True)
    e, c = dataset(where)
    for bat in [False, True]:
        m = e[(e.release == "BAT") == bat]
        t = c[(c.release == "BAT") == bat]
        a = join_groups(m, t, FACTORS)
        if bat:
            a = a.drop(columns=["site_all", "proc_all", "site_t", "proc_t", "raw_t"])
        save(a, "batadal" if bat else "hai", dest)
    d, f = primary(e), primary(c)
    save(join_groups(d, f, ["release"]), "releases", dest)
    bootstrap(d, f, dest)
    x = d[d.horizon == "60s"].copy()
    x["targets"] = x.target.map(lambda n: int(n).bit_count())
    x["sources"] = x.release.isin(["20.07", "21.03"]).map({True: "native", False: "manual"})
    w = (x.release == "22.04") & x.event.isin(["A301", "A304", "A305"])
    subsets = {
        "all": x,
        "one": x[x.targets == 1],
        "two": x[x.targets == 2],
        "native": x[x.sources == "native"],
        "manual": x[x.sources == "manual"],
        "unambiguous": x[~w],
        "excluding_2007": x[x.release != "20.07"],
    }
    save(
        pd.DataFrame(
            [[k, *v[MEASURES].sum()] for k, v in subsets.items()], columns=["cohort"] + MEASURES
        ),
        "cohorts",
        dest,
    )
    ref = pd.read_csv(where / "matched.csv", dtype={"release": str})
    mc = x.merge(ref, on=INDEX, validate="one_to_one")
    for col in ["raw", "site", "proc"]:
        mc[col + "_rate"] = mc[col] / mc.windows
    mc["delta"] = mc.proc_rate - mc.site_rate
    mr = []
    for key, v in [
        *mc.groupby("release"),
        ("all", mc),
        ("without_2007", mc[mc.release != "20.07"]),
    ]:
        mr.append(
            [
                key,
                len(v),
                len(v[v.windows > 0]),
                v.windows.sum(),
                *v[["raw_rate", "site_rate", "proc_rate", "delta"]].mean().values,
                *v[["raw_t", "site_t", "proc_t", "gain"]].mean().values,
            ]
        )
    save(
        pd.DataFrame(
            mr,
            columns=[
                "scope",
                "n",
                "matched",
                "starts",
                "raw_bg",
                "site_bg",
                "proc_bg",
                "diff_bg",
                "raw",
                "site",
                "proc",
                "diff",
            ],
        ),
        "controls",
        dest,
    )
    pp = pd.read_csv(where / "partitions.csv", dtype={"release": str, "partition": str})
    items = []
    for cohort, g in [("all", pp), ("without_2007", pp[pp.release != "20.07"])]:
        for (rule, part), u in g.groupby(["policy", "partition"]):
            files = u.drop_duplicates(["file"])
            items.append(
                [
                    cohort,
                    rule,
                    part,
                    len(u),
                    int(u.hit.sum()),
                    int(u.all_targets.sum()),
                    int(files.total.sum()),
                    int(files.outside.sum()),
                    int(files.exposure.sum()),
                ]
            )
    save(
        pd.DataFrame(
            items,
            columns=[
                "sample",
                "policy",
                "partition",
                "n",
                "hit",
                "all_targets",
                "total",
                "outside",
                "exposure",
            ],
        ),
        "groupings",
        dest,
    )
    save(
        x[
            INDEX
            + [
                "target",
                "raw_any_dt",
                "raw_t_dt",
                "site_any_dt",
                "site_t_dt",
                "proc_any_dt",
                "proc_t_dt",
                "site_all",
                "proc_all",
                "gain",
            ]
        ].sort_values(INDEX),
        "paired",
        dest,
    )
    print("Primary coverage and traffic")
    print(join_groups(d, f, ["release"]).query("horizon=='60s'").to_string(index=False))
    print("Resampling")
    print(pd.read_csv(dest / "resampling.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT / "summary")
    args = ap.parse_args()
    main(args.input, args.out)
