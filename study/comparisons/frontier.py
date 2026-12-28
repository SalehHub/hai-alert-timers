"""Compare grouping choices under retrospective limits and a prior-file rule."""

from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED
from study.comparisons.diagnostics import MAXG, curves
from study.comparisons.endpoints import DEST, truth
from study.comparisons.transfer import choose_shared
from study.flags import inputs
from study.summarize import save

LAGS = range(61)
DISPLAY = (0, 30)
PART = {"shared": SHARED, "separate": SEPARATE}
GRID = np.arange(MAXG + 1)
BUDGET = np.arange(1701)


def counts(f, ev, part):
    """Event-specific upper limits for both counting windows and one traffic curve."""
    base, _ = curves(f, ev, part)
    # Row j includes all target flags from j seconds before the labelled start.
    spans = np.zeros((len(LAGS), len(ev)), dtype=int)
    for group in part:
        times = np.flatnonzero(f & group)
        gaps = np.diff(times, prepend=-1 - MAXG)
        for k, r in enumerate(ev):
            a, b = times.searchsorted([r.begin - max(LAGS), min(r.stop, r.begin + 60)])
            marked = times[a:b]
            before = np.maximum(0, r.begin - marked)
            target = (f[marked] & group & r.mask) > 0
            np.maximum.at(spans[:, k], before[target], gaps[a:b][target])
    longest = np.maximum.accumulate(spans, axis=0)
    return base[:, 1:], longest


def pair(scope, model, ordered, rule, gap, n, sh, sp, out):
    st, a = sh
    pt, b = sp
    for j, early in enumerate(LAGS):
        gains = (b[j] & ~a[j]).sum()
        losses = (a[j] & ~b[j]).sum()
        out.append(
            [
                scope,
                model,
                ordered,
                rule,
                gap,
                early,
                n,
                a[j].sum(),
                b[j].sum(),
                gains,
                losses,
                st[0],
                pt[0],
                st[1],
                pt[1],
            ]
        )


def select(data, scope, model, ordered, rows):
    """Use 300 seconds per process as the reference. Freeze each selected period."""
    cost = {}
    dist = {}
    for name in PART:
        cost[name] = np.sum([r[name][0] for r in data], axis=0)
        dist[name] = np.concatenate([r[name][1] for r in data], axis=1)
    n = dist["separate"].shape[1]
    sep = (cost["separate"][300], dist["separate"] > 300)
    for mode, j in [("outside", 0), ("total", 1), ("same", None)]:
        if j is None:
            g = 300
        else:
            g = int(np.flatnonzero(cost["shared"][:, j] <= sep[0][j])[0])
        site = (cost["shared"][g], dist["shared"] > g)
        pair(scope, model, ordered, mode, g, n, site, sep, rows)
    if model != "ridge":
        return
    previous = {}
    paired = []
    for r in sorted(data, key=lambda row: (row["rel"], row["first"])):
        rel = r["rel"]
        if rel in previous:
            earlier = previous[rel]
            g, _, _ = choose_shared(earlier["f"])
            sh = r["shared"][0][g], r["shared"][1] > g
            paired.append([sh, (r["separate"][0][300], r["separate"][1] > 300)])
        previous[rel] = r

    def combine(j):
        traffic = np.sum([p[j][0] for p in paired], axis=0)
        mask = np.concatenate([p[j][1] for p in paired], axis=1)
        return traffic, mask

    site, sep = combine(0), combine(1)
    pair(scope, model, ordered, "previous", -1, site[1].shape[1], site, sep, rows)


def best(points, key):
    """Maximize covered attacks under every budget without interpolating points.

    For a tie, use less traffic, then the higher quantile, then the shorter period.
    Keep the selected settings at each attainable budget.
    """
    result = np.full((len(BUDGET), 5), -1, dtype=int)
    for r in points.itertuples(index=False):
        bid = getattr(r, key)
        if bid > BUDGET[-1]:
            continue
        candidate = (r.hit, -bid, r.q, -r.gap, r.total)
        if candidate > tuple(result[bid]):
            result[bid] = candidate
    running = (-1,) * 5
    for i in BUDGET:
        running = max(running, tuple(result[i]))
        result[i] = running
    ok = result[:, 0] >= 0
    result[ok, 1] *= -1
    result[ok, 3] *= -1
    return result


def envelope(grid):
    outputs = []
    for scope, early, metric in product(("all", "later"), DISPLAY, ("outside", "total")):
        sub = grid[(grid.scope == scope) & (grid.early == early)]
        series = {"scope": scope, "early": early, "metric": metric, "limit": BUDGET}
        for scheme in PART:
            points = sub[sub.scheme == scheme]
            bestset = best(points, metric)
            for j, label in enumerate(["hit", "used", "q", "gap", "total"]):
                series[scheme + "_" + label] = bestset[:, j]
        outputs.append(pd.DataFrame(series))
    return pd.concat(outputs, ignore_index=True)


def write(frame, name):
    frame.to_csv(
        DEST / f"{name}.csv",
        index=False,
        lineterminator="\n",
    )


def run():
    events = truth()
    strata = defaultdict(list)
    for rel, key, model, q, ordered, warm, f in inputs():
        if rel == "BAT" or (q != 9990 and (model != "ridge" or ordered)):
            continue
        ev = list(events[events.file == key].itertuples(index=False))
        info = {"f": f, "rel": rel, "first": ev[0].first, "last": ev[-1].last}
        for name, part in PART.items():
            tr, d = counts(f, ev, part)
            info[name] = tr, d
        for scope in ["all"] + (["later"] if rel != "20.07" else []):
            strata[model, q, ordered, scope].append(info)

    rows, grid = [], []
    for (model, q, ordered, scope), data in sorted(strata.items()):
        if q == 9990:
            select(data, scope, model, ordered, rows)
        if model != "ridge" or ordered:
            continue
        for scheme in PART:
            traffic = np.sum([r[scheme][0] for r in data], axis=0)
            dist = np.concatenate([r[scheme][1] for r in data], axis=1)
            for early in DISPLAY:
                hit = (dist[early, None, :] > GRID[:, None]).sum(axis=1)
                grid.append(
                    pd.DataFrame(
                        {
                            "scope": scope,
                            "q": q,
                            "scheme": scheme,
                            "early": early,
                            "gap": GRID,
                            "hit": hit,
                            "outside": traffic[:, 0],
                            "total": traffic[:, 1],
                        }
                    )
                )
    columns = "scope model ordered rule gap early n shared separate gain loss site_out proc_out site_total proc_total"
    comparisons = pd.DataFrame(rows, columns=columns.split())
    save(comparisons, "limits", DEST)
    grid = pd.concat(grid, ignore_index=True)
    write(grid, "settings")
    bests = envelope(grid)
    write(bests, "frontiers")


if __name__ == "__main__":
    run()
