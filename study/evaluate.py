"""Score notifications against the event labels after replaying each complete recording."""

from __future__ import annotations

import argparse
import itertools as it
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.flags import inputs
from study.paths import OUT, RECORDS

ALL_SOURCES = sum(SEPARATE)
GAPS = [0, 1, 10, 30, 60, 120, 300, 600, 900]


def partitions(n=4):
    """All set partitions in restricted-growth order, expressed as bit masks."""
    if n == 1:
        yield (1,)
    else:
        high = 1 << (n - 1)
        for items in partitions(n - 1):
            for j in range(len(items)):
                yield items[:j] + (items[j] | high,) + items[j + 1 :]
            yield items + (high,)


def digits(mask):
    return "".join(str(j) for j in range(1, 5) if mask & (1 << (j - 1)))


def keyname(part):
    return "/".join(map(digits, part))


def first(ticks, flags, mask, onset):
    idx = np.flatnonzero(flags & mask)
    return int(ticks[idx[0]] - onset) if idx.size else -1


def any_in(t, starts, width):
    return np.searchsorted(t, starts + width) > np.searchsorted(t, starts)


def matches(beg, span, n, warm, times, raw, site, proc, target, prefix):
    """All nearby starts with an attack-free 300-s guard on either side."""
    starts = np.arange(max(warm + 300, beg - 3600), min(n - span - 300, beg + 3600) + 1)
    # Equal cumulative counts at the two boundaries exclude any attack inside.
    starts = starts[prefix[starts + span + 300] == prefix[starts - 300]]
    if len(starts) == 0:
        return [0, 0, 0, 0]
    res = [len(starts)]
    for mask in [raw, site, proc]:
        ts = times[(mask & target) > 0]
        res.append(int(any_in(ts, starts, span).sum()))
    return res


class Window(NamedTuple):
    """Delays are relative to onset. A missing message has delay -1."""

    any_source: int
    target: int
    sources: int


def measure(ticks, sent, target, onset):
    return Window(
        first(ticks, sent, ALL_SOURCES, onset),
        first(ticks, sent, target, onset),
        int(np.bitwise_or.reduce(sent, initial=0)),
    )


def target_mask(event):
    # BATADAL has event times but no process-level target labels.
    if event.release == "BAT":
        return ALL_SOURCES
    return sum(1 << (int(source) - 1) for source in event.targets)


def explain_suppression(event, delay, ticks, active, shared, separate, labeled, gap):
    """Identify the flag that kept the shared timer closed at a separate send."""
    onset = event.begin
    index = np.searchsorted(ticks, onset + delay)
    previous = index - 1
    triggering = separate[index] & target_mask(event)

    # A suppressed flag refreshes the clock, so the last send may be much older.
    last_send = np.flatnonzero(shared[:index])[-1]
    return [
        event.release,
        event.file,
        event.event,
        event.targets,
        delay,
        digits(triggering),
        ticks[previous] - onset,
        digits(active[previous]),
        ticks[last_send] - onset,
        digits(shared[last_send]),
        int(labeled[ticks[previous]]),
    ]


def partition_rows(ticks, active, attacks, outside, exposure, gap, policy):
    """Cover all 15 ways to assign four sources to timers."""
    for groups in partitions():
        sent, counts = replay(ticks, active, groups, gap, policy)
        total = int(counts.sum())
        background = int(counts[outside].sum())
        for event in attacks:
            end = min(event.begin + 60, event.stop)
            target = target_mask(event)
            start, stop = np.searchsorted(ticks, [event.begin, end])
            sources = int(np.bitwise_or.reduce(sent[start:stop], initial=0))
            yield [
                event.release,
                event.file,
                event.event,
                policy,
                keyname(groups),
                len(groups),
                int(bool(sources & target)),
                int(sources & target == target),
                total,
                background,
                exposure,
            ]


def run(outdir, flagdir):
    truth = pd.read_csv(RECORDS / "events.csv", dtype={"release": str, "targets": str})
    outcomes, traffic, controls, witnesses, grouped = [], [], [], [], []
    for release, key, model, q, ordered, warm, flags in inputs(flagdir):
        if ordered and q != 9990:
            continue
        bat = release == "BAT"
        primary = model == "ridge" and q == 9990 and not ordered and not bat
        attacks = list(truth[truth.file == key].itertuples(index=False))
        labeled = np.zeros(len(flags), dtype=bool)
        for event in attacks:
            if not warm <= event.begin < event.stop <= len(flags):
                raise ValueError(f"Event {event.event} outside the scored interval in {key}")
            labeled[event.begin : event.stop] = True
        prefix = np.r_[0, np.cumsum(labeled)]
        ticks = np.flatnonzero(flags)
        active = flags[ticks]
        outside = ~labeled[ticks]
        exposure = len(flags) - warm - int(labeled.sum())

        gaps = [6, 1, 12, 24] if bat else ([300] if ordered else GAPS)
        for gap, policy in it.product(gaps, ("quiet", "fixed")):
            info = [release, key, model, q, ordered, gap, policy]
            # Replay the complete file once. Labels only determine where we
            # count the messages. They never reset the clock.
            shared, shared_count = replay(ticks, active, SHARED, gap, policy)
            separate, separate_count = replay(ticks, active, SEPARATE, gap, policy)
            traffic.append(
                [
                    *info,
                    exposure,
                    int(outside.sum()),
                    len(ticks),
                    int(shared_count[outside].sum()),
                    int(separate_count[outside].sum()),
                    int(shared_count.sum()),
                    int(separate_count.sum()),
                ]
            )
            for event in attacks:
                onset = event.begin
                target = target_mask(event)
                for horizon in ["full"] if bat else ["60s", "full"]:
                    end = min(event.stop, onset + 60) if horizon == "60s" else event.stop
                    window = slice(*np.searchsorted(ticks, [onset, end]))
                    raw, site, process = (
                        measure(ticks[window], signal[window], target, onset)
                        for signal in (active, shared, separate)
                    )
                    outcomes.append([*info, event.event, horizon, target, *raw, *site, *process])
                    if not (primary and gap == 300 and policy == "quiet" and horizon == "60s"):
                        continue

                    width = end - onset
                    reference = matches(
                        onset,
                        width,
                        len(flags),
                        warm,
                        ticks,
                        active,
                        shared,
                        separate,
                        target,
                        prefix,
                    )
                    controls.append([release, key, event.event, width, *reference])
                    if process.target >= 0 and site.target < 0:
                        witnesses.append(
                            explain_suppression(
                                event, process.target, ticks, active, shared, separate, labeled, gap
                            )
                        )
            if primary and gap == 300:
                grouped.extend(
                    partition_rows(ticks, active, attacks, outside, exposure, gap, policy)
                )
    write_results(outdir, traffic, outcomes, controls, witnesses, grouped)


def write_results(outdir, traffic, outcomes, controls, witnesses, grouped):
    outputs = {
        "traffic": (
            traffic,
            "nonattack_ticks active_outside active_total site_out proc_out site_total proc_total",
        ),
        "outcomes": (
            outcomes,
            "event horizon target raw_any raw_t raw_set site_any site_t site_set proc_any proc_t proc_set",
        ),
        "matched": (controls, "release file event width windows raw site proc"),
        "witnesses": (
            witnesses,
            "release file event targets offset triggering previous_offset previous_sources site_offset site_sources previous_attack",
        ),
        "partitions": (
            grouped,
            "release file event policy partition groups hit all_targets total outside exposure",
        ),
    }
    outdir.mkdir(exist_ok=True, parents=True)
    for tag, (rows, header) in outputs.items():
        if tag in ("traffic", "outcomes"):
            header = "release file model q ordered gap policy " + header
        out = pd.DataFrame(rows, columns=header.split())
        print(tag, len(out), flush=True)
        out.to_csv(outdir / f"{tag}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--flags", type=Path, default=RECORDS / "flags")
    opt = parser.parse_args()
    run(opt.out, opt.flags)
