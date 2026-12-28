"""Secondary endpoints and sensitivity to the first labelled sample in HAI."""

from collections import Counter
from itertools import combinations_with_replacement, product
from math import factorial, prod

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.comparisons import grouped
from study.comparisons.alternatives import policies
from study.evaluate import digits
from study.flags import inputs
from study.paths import OUT, RECORDS
from study.summarize import save

DEST = OUT / "diagnostics"
EARLY = (0, 1, 2, 3, 5, 10, 30, 60, 300)


def truth():
    data = pd.read_csv(RECORDS / "events.csv", dtype={"release": str, "targets": str})
    data = data[data.release != "BAT"].copy()
    data["mask"] = data.targets.map(lambda s: sum(1 << (int(c) - 1) for c in s))
    return data


def datasets(rel):
    return [rel, "all"] + (["later"] if rel != "20.07" else [])


def timing(t, bits, sent, events, seconds=60, early=0):
    """For a queued notice, require both a trigger and a send inside the window."""
    first = []
    for ev in events:
        a = ev.begin
        z = min(ev.stop, a + seconds) if seconds else ev.stop
        left = t.searchsorted(a - early)
        right = sent.searchsorted(z)
        trigger = np.flatnonzero(bits[left:right] & ev.mask)
        first.append(sent[left + trigger[0]] - a if trigger.size else np.nan)
    return np.array(first)


def timeline(f, key, ev, t, traces):
    """Per-event record including the last shared message before the labelled start."""
    shared = traces["shared"][0]
    proc = traces["separate"][0]
    new = traces["first"][0]
    only_plant = (f[t] & 7) != 0
    plant, _ = replay(t[only_plant], f[t[only_plant]] & 7, SHARED, 300, "quiet")
    nosim = np.zeros_like(shared)
    nosim[only_plant] = plant
    prior = np.flatnonzero(shared)
    for r in ev:
        a, b = r.begin, min(r.stop, r.begin + 60)
        lo, hi = t.searchsorted([a, b])
        prev = prior[prior < lo]
        last = prev[-1] if prev.size else None
        mask = shared[last] if last is not None else 0
        named = prev[(shared[prev] & r.mask) != 0]

        def delay(bits, lo=lo, hi=hi, r=r, a=a):
            found = np.flatnonzero(bits[lo:hi] & r.mask)
            return int(t[lo + found[0]] - a) if found.size else -1

        flag, site, first, sep, plain = map(delay, [f[t], shared, new, proc, nosim])
        if flag == -1:
            category = "no_flag"
        elif sep == -1:
            category = "own_history"
        elif site != -1:
            category = "both"
        else:
            category = "separate_only"
        yield [
            r.release,
            key,
            r.event,
            r.targets,
            category,
            flag,
            site,
            first,
            sep,
            plain,
            a - t[last] if last is not None else -1,
            digits(mask) or "-",
            int(bool(r.mask & mask)),
            a - t[named[-1]] if named.size else -1,
            int(bool(np.any(shared[lo:hi]))),
            int(bool(np.any(proc[lo:hi]))),
        ]


def resampling():
    """Enumerate multisets per stratum and restore the probability of ordered draws."""
    frame = pd.read_csv(OUT / "summary/files_primary.csv", dtype={"release": str})
    out = []
    for sample, sub in [("all", frame), ("later", frame[frame.release != "20.07"])]:
        groups, denom = [], 1
        for _, files in sub.groupby("release"):
            k = len(files)
            a = files[["n", "gain"]].to_numpy()
            denom *= k**k
            group = []
            for ind in combinations_with_replacement(range(k), k):
                weight = factorial(k) // prod(factorial(x) for x in Counter(ind).values())
                group.append((*a[list(ind)].sum(axis=0), weight))
            groups.append(group)
        values = []
        for rows in product(*groups):
            n, gain, w = zip(*rows)
            values.append((100 * sum(gain) / sum(n), prod(w)))
        pct, freq = np.array(sorted(values)).T
        cumulative = freq.cumsum()
        lo, hi = pct[cumulative.searchsorted(np.array([0.025, 0.975]) * denom)]
        out.append([sample, len(sub), len(values), denom, lo, hi])
    save(
        pd.DataFrame(out, columns=["scope", "files", "profiles", "ordered_draws", "p025", "p975"]),
        "exact_resampling",
        DEST,
    )


def detector_rows(f, ev, key, rel, method, q):
    """Direct g=300 replays at all quantiles for both clock rules."""
    lab = np.zeros(len(f), bool)
    for r in ev:
        lab[r.begin : r.stop] = True
    t = np.flatnonzero(f)
    marks = f[t]
    for policy in ("quiet", "fixed"):
        shared, sc = replay(t, marks, SHARED, 300, policy)
        sep, pc = replay(t, marks, SEPARATE, 300, policy)
        for pre in (0, 30):
            raw, a, b = [np.isfinite(timing(t, m, t, ev, 60, pre)) for m in (marks, shared, sep)]
            yield [
                rel,
                key,
                method,
                q,
                policy,
                pre,
                len(ev),
                raw.sum(),
                a.sum(),
                b.sum(),
                (b & ~a).sum(),
                (a & ~b).sum(),
                sc[~lab[t]].sum(),
                pc[~lab[t]].sum(),
                sc.sum(),
                pc.sum(),
            ]


def timer_activity(flags, events, warm):
    """Count eligible seconds outside attacks with a flag in the preceding 300 seconds."""
    ticks = np.arange(len(flags))
    eligible = ticks >= warm
    for event in events:
        eligible[event.begin:event.stop] = False
    # Shift by one tick so a new flag cannot suppress itself.
    last = np.maximum.accumulate(np.where(flags, ticks, -301))
    active = ticks[1:] - last[:-1] <= 300
    return eligible.sum(), (active & eligible[1:]).sum()


def run():
    activity = []
    variants = []
    annotations = truth()
    summary, detail, queued, elapsed, bat = [], [], [], [], []
    for rel, key, method, q, ordered, warm, f in inputs():
        if rel == "BAT":
            if method == "ridge" and q == 9990:
                events = pd.read_csv(RECORDS / "events.csv").query("file == @key")
                t = np.flatnonzero(f)
                for name, part in [("shared", SHARED), ("separate", SEPARATE)]:
                    bits, _ = replay(t, f[t], part, 6, "quiet")
                    for r in events.itertuples(index=False):
                        lo, hi = t.searchsorted([r.begin, r.stop])
                        m = np.bitwise_or.reduce(bits[lo:hi], initial=0)
                        bat.append([key, r.event, name, *[int(bool(m & bit)) for bit in SEPARATE]])
            continue
        if ordered:
            continue
        ev = list(annotations[annotations.file == key].itertuples(index=False))
        variants.extend(detector_rows(f, ev, key, rel, method, q))
        if rel != "20.07":
            activity.append((method, q, *timer_activity(f, ev, warm)))
        if q != 9990:
            continue
        lab = np.zeros(len(f), bool)
        for r in ev:
            lab[r.begin : r.stop] = True
        t, traces = policies(f, 300)
        flags = f[t]
        full = method == "ridge"
        if full:
            detail.extend(timeline(f, key, ev, t, traces))
        alerts = {}
        for scheme, (bits, ct) in traces.items():
            keep = bits != 0
            alerts[scheme] = (t[keep], t[keep], bits[keep], int(ct[~lab[t]].sum()), int(ct.sum()))
        if full:
            for check, scheduled in product((30, 60, 300), (False, True)):
                start, sent, mask = grouped.periodic(f, 300, check, scheduled)
                unique = np.unique(sent)
                name = f"scheduled{check}" if scheduled else f"check{check}"
                alerts[name] = (start, sent, mask, int((~lab[unique]).sum()), len(unique))
                for i in range(len(sent)):
                    queued.append([key, check, int(scheduled), start[i], sent[i], digits(mask[i])])
        for scheme, (start, sent, mask, outside, total) in alerts.items():
            # Count one message per check tick, even when several bits arrived.
            for horizon in [60, 300, 0] if full else [60]:
                for pre in EARLY if horizon == 60 and full else (0, 30) if horizon == 60 else (0,):
                    offsets = timing(start, mask, sent, ev, horizon, pre)
                    anyoffset = timing(start, np.full_like(mask, 15), sent, ev, horizon, pre)
                    raw = timing(t, flags, t, ev, horizon, pre)
                    hits = int(np.isfinite(offsets).sum())
                    if full and horizon == 60 and pre in (0, 30):
                        elapsed.extend(
                            [
                                key,
                                r.event,
                                scheme,
                                pre,
                                int(np.isfinite(v)),
                                int(v) if np.isfinite(v) else "",
                            ]
                            for r, v in zip(ev, offsets)
                        )
                    for scope in datasets(rel):
                        summary.append(
                            [
                                scope,
                                method,
                                scheme,
                                horizon,
                                pre,
                                len(ev),
                                int(np.isfinite(raw).sum()),
                                hits,
                                int(np.isfinite(anyoffset).sum()),
                                outside,
                                total,
                            ]
                        )
    cols = [
        "scope",
        "model",
        "scheme",
        "horizon",
        "early",
        "n",
        "raw",
        "hit",
        "any_source",
        "outside",
        "total",
    ]
    table = pd.DataFrame(summary, columns=cols).groupby(cols[:5], as_index=False).sum()
    save(table, "windows", DEST)
    record = pd.DataFrame(
        detail,
        columns=[
            "release",
            "file",
            "event",
            "targets",
            "category",
            "flag",
            "shared",
            "first",
            "separate",
            "no_sim",
            "last_age",
            "last_sources",
            "last_target",
            "target_age",
            "any_shared",
            "any_separate",
        ],
    )
    save(record, "message_history", DEST)
    save(
        pd.DataFrame(
            queued, columns=["file", "interval", "scheduled_close", "activation", "sent", "sources"]
        ),
        "queued",
        DEST,
    )
    save(
        pd.DataFrame(elapsed, columns=["file", "event", "scheme", "early", "hit", "offset"]),
        "offsets",
        DEST,
    )
    save(
        pd.DataFrame(
            bat, columns=["file", "event", "scheme", "level", "flow", "status", "pressure"]
        ),
        "bat_sources",
        DEST,
    )
    cols = [
        "release",
        "file",
        "model",
        "q",
        "policy",
        "early",
        "n",
        "raw",
        "shared",
        "separate",
        "gain",
        "loss",
        "site_out",
        "proc_out",
        "site_total",
        "proc_total",
    ]
    variants = pd.DataFrame(variants, columns=cols)
    save(variants, "detector_files", DEST)
    # Pool seconds across later releases before calculating the percentage.
    counts = pd.DataFrame(activity, columns=["model", "q", "eligible", "active"])
    totals = counts.groupby(["model", "q"]).sum()
    totals["percent"] = (100 * totals.active / totals.eligible).round(2)
    later = variants.query("release != '20.07' and policy == 'quiet' and early == 0")
    coverage = later.groupby(["model", "q"])[["shared", "separate", "gain"]].sum()
    save(totals.join(coverage).reset_index(), "timer_occupancy", DEST)
    resampling()


if __name__ == "__main__":
    run()
