"""Write the six main data tables as CSV files."""

from __future__ import annotations

import csv
import operator

import numpy as np
import pandas as pd

from study.paths import OUT, RECORDS


def load_table(path, folder=OUT):
    return pd.read_csv(
        folder / (path + ".csv"), dtype={"release": str, "partition": str, "scope": str}
    )


def counts(series, keys):
    return [operator.index(series[k]) for k in keys.split()]


def tables():
    tests = load_table("files", RECORDS)
    tests = tests[(tests.step_s == 1) & tests.file.str.contains("_test")]
    data = []
    fits = load_table("parameters", RECORDS)
    fits = fits[fits.ordered == 0].groupby("release").first()
    for name, group in tests.groupby("release", sort=True):
        rec = fits.loc[name]
        data.append(
            [
                name,
                group.dimensions.iloc[0],
                rec.fit_n,
                rec.scale_n,
                rec.cal_n,
                len(group),
                group.rows.sum(),
                group.positive.sum(),
                group.events.sum(),
            ]
        )
    data.append(["Total", "", *np.array([x[2:] for x in data]).sum(axis=0)])
    yield (
        "datasets",
        "release channels fitting scaling calibration files observations attack_seconds attacks",
        data,
    )

    w = load_table("diagnostics/windows")
    w = w[(w.model == "ridge") & (w.horizon == 60)].set_index(["scope", "early", "scheme"])
    schemes = ["shared", "first", "separate"]
    body = []
    for scope in ["20.07", "21.03", "22.04", "23.05", "all", "later"]:
        base = w.loc[(scope, 0, "shared")]
        row = [
            {"all": "All four", "later": "Later three"}.get(scope, scope),
            *counts(base, "n raw"),
        ]
        for early in [0, 30]:
            row.extend(w.loc[(scope, early, k), "hit"] for k in schemes)
        row.extend(w.loc[(scope, 0, k), "outside"] for k in schemes)
        body.append(row)
    fields = (
        "cohort n raw shared first separate shared30 first30 separate30 site_out first_out proc_out"
    )
    yield "main", fields, body

    sub = load_table("summary/cohorts").set_index("cohort")
    strict = load_table("diagnostics/native_concurrent").groupby("scheme").concurrent.sum()
    rows = []
    for label, name, stat in [
        ("Any process", "all", "any"),
        ("At least one target", "all", "t"),
        ("All targets", "all", "all"),
        ("Single target", "one", "t"),
        ("Either of two targets", "two", "t"),
        ("Both targets", "two", "all"),
        ("Native labels, event", "native", "t"),
        ("Native labels, sample", "native", "concurrent"),
        ("Manual, event", "manual", "t"),
    ]:
        r = sub.loc[name]
        pair = (
            counts(strict, "site proc")
            if stat == "concurrent"
            else counts(r, f"site_{stat} proc_{stat}")
        )
        rows.append([label, str(r.n), *pair])
    yield "targets", "definition attacks shared separate", rows

    methods = {
        "ridge": "Ridge regression",
        "pca": "PCA",
        "level": "Mean deviation",
        "forest": "Isolation Forest",
    }
    trials = [(k, p, 9990) for p in ["quiet", "fixed"] for k in methods]
    trials.extend(("ridge", "quiet", q) for q in [9500, 9900, 9999])
    v = load_table("diagnostics/detector_files")
    rows = []
    for k, p, q in trials:
        setting = v[(v.model == k) & (v.policy == p) & (v.q == q)]
        for label, files in [("All", setting), ("Later", setting[setting.release != "20.07"])]:
            agg = files.groupby("early").sum(numeric_only=True)
            a, b = agg.loc[0], agg.loc[30]
            rows.append(
                [
                    methods[k],
                    p.capitalize(),
                    str(q / 10000),
                    label,
                    *counts(a, "raw shared separate gain loss"),
                    *counts(b, "shared separate"),
                    *counts(a, "site_out proc_out"),
                ]
            )
    yield (
        "detectors",
        "method rule quantile cohort raw shared separate gain loss shared30 separate30 site_out proc_out",
        rows,
    )

    parts = load_table("summary/groupings")
    parts = parts[parts.policy == "quiet"].set_index(["sample", "partition"])
    allparts = parts.loc["all"].copy()
    allparts["keys"] = allparts.index.str.count("/") + 1
    rows = []
    for p in allparts.sort_values(["keys", "outside"]).index:
        rows.append(
            [
                p,
                *counts(parts.loc[("all", p)], "hit all_targets outside"),
                *counts(parts.loc[("without_2007", p)], "hit all_targets outside"),
            ]
        )
    yield "partitions", "partition hit all_targets outside later_hit later_all later_outside", rows

    d = load_table("diagnostics/limits").set_index(["scope", "model", "ordered", "rule", "early"])
    rows = []
    for scope, method, ordered, rule in [
        ("all", "ridge", 0, "outside"),
        ("later", "ridge", 0, "outside"),
        ("later", "pca", 0, "outside"),
        ("later", "level", 0, "outside"),
        ("later", "forest", 0, "outside"),
        ("later", "ridge", 0, "total"),
        ("later", "ridge", 1, "outside"),
        ("all", "ridge", 0, "previous"),
        ("later", "ridge", 0, "previous"),
        ("all", "ridge", 1, "previous"),
        ("later", "ridge", 1, "previous"),
    ]:
        a = d.loc[(scope, method, ordered, rule, 0)]
        b = d.loc[(scope, method, ordered, rule, 30)]
        name = "All" if scope == "all" else "Later"
        if ordered:
            name += " (ordered)"
        rows.append(
            [
                name,
                {"ridge": "Ridge", "pca": "PCA", "level": "Mean", "forest": "Forest"}[method],
                rule.capitalize() if rule != "previous" else "Prior",
                str(a.n),
                str(a.gap) if a.gap >= 0 else "",
                *counts(a, "shared separate gain loss"),
                *counts(b, "shared separate gain loss"),
                *counts(a, "site_out proc_out site_total proc_total"),
            ]
        )
    fields = "sample detector limit attacks g shared separate gains losses shared30 separate30 gains30 losses30 site_out proc_out site_total proc_total"
    yield "budgets", fields, rows


def main():
    dest = OUT / "tables"
    dest.mkdir(exist_ok=True)
    for i, (name, columns, rows) in enumerate(tables(), 2):
        with (dest / f"table-{i}-{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(rows)


if __name__ == "__main__":
    main()
