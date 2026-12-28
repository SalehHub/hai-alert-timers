"""Find the quiet periods for which separate timers cover an additional attack."""

import math

import numpy as np
import pandas as pd

from alert_timers import SEPARATE, SHARED, replay
from study.flags import primary_flags
from study.paths import LABELS, OUT, RAW, RECORDS
from study.summarize import save


def distance(times, tick):
    """A flag can send only if its distance to the last flag exceeds the quiet period."""
    i = times.searchsorted(tick)
    return int(tick - times[i - 1]) if i else math.inf


def limits(event, flags, by_source):
    end = min(event.stop, event.begin + 60)
    keys = [1 << (int(v) - 1) for v in event.targets]
    offsets = np.flatnonzero(flags[event.begin : end] & sum(keys))
    shared = separate = 0
    sent = [-1, -1]
    for offset in offsets:
        t = event.begin + offset
        site = distance(by_source[15], t)
        process = max(distance(by_source[k], t) for k in keys if flags[t] & k)
        shared = max(shared, site)
        separate = max(separate, process)
        for i, gap in enumerate((site, process)):
            if gap > 300 and sent[i] < 0:
                sent[i] = int(offset)
    # For integer periods the gain starts at the shared distance and ends
    # one tick before the separate distance. An empty range means no gain.
    lower = str(shared) if shared < separate else ""
    upper = str(separate - 1) if shared < separate else ""
    return [str(shared), str(separate), lower, upper, int(shared <= 300 < separate), *sent]


def concurrent(flags, events, spans):
    """Count a message only while a target's own process label is active."""
    ticks = np.flatnonzero(flags)
    for name, groups in [("site", SHARED), ("proc", SEPARATE)]:
        messages = np.zeros_like(flags)
        messages[ticks] = replay(ticks, flags[ticks], groups, 300, "quiet")[0]
        for event in events:
            end = min(event.stop, event.begin + 60)
            target = sum(1 << (int(v) - 1) for v in event.targets)
            any_time = np.any(messages[event.begin : end] & target)
            inside = False
            for span in spans.get_group((event.file, event.event)).itertuples():
                start = event.begin + span.start_delta
                stop = min(event.stop + span.stop_delta, end)
                if (messages[start:stop] & (1 << (span.target - 1))).any():
                    inside = True
                    break
            yield [event.release, event.file, event.event, name, int(any_time), int(inside)]


def main():
    data = pd.read_csv(RECORDS / "events.csv", dtype={"release": str, "targets": str})
    ids = pd.read_csv(LABELS / "manual.csv").set_index(["file", "event"]).manual_id
    timing = (OUT / "diagnostics" if RAW else LABELS) / "native_timing.csv"
    spans = pd.read_csv(timing).groupby(["file", "event"])
    flags = primary_flags()
    rows, native = [], []
    for file, group in data[data.release != "BAT"].groupby("file"):
        values = flags[file]
        by_source = {k: np.flatnonzero(values & k) for k in (*SEPARATE, 15)}
        events = list(group.itertuples(index=False))
        for event in events:
            rows.append(
                [
                    event.release,
                    file,
                    event.event,
                    ids.at[(file, event.event)],
                    event.targets,
                    *limits(event, values, by_source),
                ]
            )
        if events[0].release in ("20.07", "21.03"):
            native.extend(concurrent(values, events, spans))
    fields = (
        "release file event manual_id targets D_shared D_separate gain_from_g "
        "gain_through_g gain_at_300 shared_delay separate_delay"
    )
    pd.DataFrame(rows, columns=fields.split()).to_csv(
        OUT / "intervals.csv", index=False, lineterminator="\n"
    )
    columns = "release file event scheme permissive concurrent"
    save(pd.DataFrame(native, columns=columns.split()), "native_concurrent", OUT / "diagnostics")


if __name__ == "__main__":
    main()
