"""Separate labels from measurements and identify the training and test recordings."""

from __future__ import annotations

import csv
import io
import re
import zipfile

import numpy as np
import pandas as pd

from study.paths import CACHE, DATA, LABELS, OUT

# Number of test and training recordings, in that order.
FILE_COUNTS = {
    "20.07": (2, 2),
    "21.03": (5, 3),
    "22.04": (4, 6),
    "23.05": (2, 4),
    "BAT": (2, 1),
}
RELEASES = tuple(FILE_COUNTS)


def runs(y):
    """Half-open intervals of positive seconds or hours."""
    v = np.diff(np.r_[0, np.asarray(y, dtype=np.int8), 0])
    return list(zip(np.flatnonzero(v == 1), np.flatnonzero(v == -1)))


def read_recording(key, folder=CACHE):
    """Read a prepared sensor matrix and its channel assignments."""
    data = np.load(folder / f"{key}.npy", allow_pickle=False)
    channels = pd.read_csv(folder / f"{key}.csv")
    return data, channels.group.to_numpy(), channels.channel.to_numpy()


def read_hai(archive, release, part, index):
    prefix = "hai-" if release == "23.05" else ""
    path = f"hai-{release}/{prefix}{part}{index}.csv"
    data = archive.read(path)
    frame = pd.read_csv(io.BytesIO(data), sep=";" if release == "20.07" else ",")
    times = pd.to_datetime(frame.iloc[:, 0], format="%Y-%m-%d %H:%M:%S")

    if release == "23.05" and part == "test":
        label_path = f"hai-23.05/label-test{index}.csv"
        raw_labels = archive.read(label_path)
        labels = pd.read_csv(io.BytesIO(raw_labels))
        # The second label file records minutes, even though each row is one second.
        clock = times if index == 1 else times.dt.floor("min")
        if not clock.equals(pd.to_datetime(labels.timestamp)):
            raise ValueError(f"Label times do not line up with {path}")
        attacks = labels.label.to_numpy()
    elif release == "23.05":
        attacks = np.zeros(len(frame), dtype=int)
    else:
        attacks = frame[next(c for c in frame if c.lower() == "attack")].to_numpy()

    columns = [c for c in frame if re.match(r"^(P[1-4]_|x100[123]_)", c)]
    # Channels with prefixes x1001, x1002 and x1003 belong to the boiler (P1).
    groups = np.array([int(c[1]) if c.startswith("P") else 1 for c in columns])
    return frame, times, attacks, columns, groups


def read_batadal(part, index, schedule):
    if part == "train":
        path = "BATADAL_dataset03.csv"
    elif index == 1:
        path = "BATADAL_dataset04.csv"
    else:
        path = "BATADAL_test_dataset.csv"
    if path == "BATADAL_test_dataset.csv":
        with zipfile.ZipFile(DATA / "BATADAL_test_dataset.zip") as archive:
            data = archive.read(path)
    else:
        data = (DATA / path).read_bytes()

    frame = pd.read_csv(io.BytesIO(data), skipinitialspace=True)
    times = pd.to_datetime(frame.iloc[:, 0], format="%d/%m/%y %H")
    columns = [c for c in frame if c not in ("ATT_FLAG", "DATETIME")]
    groups = np.array(["LFSP".index(c[0]) + 1 for c in columns])
    attacks = np.zeros(len(frame), dtype=int)
    if part == "test":
        # The published schedule includes the last hour of each attack.
        for row in schedule:
            if int(row["record"]) == index:
                start = pd.to_datetime(row["start"], format="%Y-%m-%d %H")
                end = pd.to_datetime(row["end_inclusive"], format="%Y-%m-%d %H")
                selected = times.between(start, end)
                if selected.sum() != int(row["hours"]):
                    raise ValueError(f"The BATADAL schedule does not fit {path}")
                attacks[selected] = 1
    return frame, times, attacks, columns, groups


def training_mask(key, stamps, measurements, attacks, test_times):
    """Exclude the labeled training file and exact duplicates of test samples."""
    keep = np.ones(len(attacks), dtype=bool)
    if attacks.any():
        keep[:] = False
    for other, times in test_times.items():
        _, train_rows, test_rows = np.intersect1d(
            stamps, times, assume_unique=True, return_indices=True
        )
        if len(train_rows):
            test = np.load(CACHE / f"{other}.npy", mmap_mode="r")
            if not np.array_equal(measurements[train_rows], test[test_rows]):
                raise ValueError(f"Time overlap with different measurements in {key} and {other}")
            keep[train_rows] = False
    return keep


def load_labels(name):
    with (LABELS / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def prepare(archive):
    files, events = [], []
    controllers = {
        (r["release"], int(r["file"])): r["process_sets_in_event_order"].split()
        for r in load_labels("targets.csv")
    }
    schedule = load_labels("batadal.csv")
    for release, (ntest, ntrain) in FILE_COUNTS.items():
        names = None
        recorded = {}
        dates = []
        # Read test times first so we can identify duplicates before fitting.
        for part, count in [("test", ntest), ("train", ntrain)]:
            for i in range(1, count + 1):
                key = f"{release}_{part}{i}"
                if release == "BAT":
                    df, times, y, cols, groups = read_batadal(part, i, schedule)
                    step = 3600
                else:
                    df, times, y, cols, groups = read_hai(archive, release, part, i)
                    step = 1
                if names is not None and names != cols:
                    raise ValueError(f"Sensor columns changed in {key}")
                names = cols
                if not np.all(times.diff().dt.total_seconds().values[1:] == step):
                    raise ValueError(f"Sampling interval changed in {key}")
                x = df[cols].to_numpy(np.float64)
                if not np.isfinite(x).all() or not set(y) <= {0, 1}:
                    raise ValueError(f"Invalid measurements or labels in {key}")
                stamp = times.to_numpy(dtype="datetime64[s]").astype(np.int64)
                if part == "test":
                    recorded[key] = stamp
                    keep = np.ones(len(y), dtype=bool)
                else:
                    keep = training_mask(key, stamp, x, y, recorded)
                if keep.any():
                    first, last = stamp[keep][[0, -1]]
                    if last - first != (keep.sum() - 1) * step or any(
                        first <= end and last >= start for start, end in dates
                    ):
                        raise ValueError(f"Disjoint or overlapping sample times in {key}")
                    dates.append((first, last))
                segs = runs(y)
                if part == "test" and (release, i) in controllers:
                    if len(segs) != len(controllers[release, i]):
                        raise ValueError(f"Missing target labels for {key}")
                for j, (a, b) in enumerate(segs if part == "test" else [], 1):
                    if release in ("20.07", "21.03"):
                        ps = [df[f"attack_P{k}"].values[a:b] for k in (1, 2, 3)]
                        targets = "".join(str(k) for k, v in enumerate(ps, 1) if v.any())
                        if not targets:
                            raise ValueError(f"Missing process label in {key} at {a}")
                    elif release == "BAT":
                        targets = "-"
                    else:
                        targets = controllers[release, i][j - 1]
                    events.append(
                        [
                            release,
                            key,
                            f"A{i}{j:02d}",
                            a,
                            b,
                            b - a,
                            str(times[a]),
                            str(times[b - 1]),
                            targets,
                        ]
                    )
                files.append(
                    [
                        release,
                        key,
                        times[0],
                        times.iloc[-1],
                        step,
                        len(x),
                        len(cols),
                        len(segs),
                        int(y.sum()),
                        int(keep.sum()),
                    ]
                )
                np.save(CACHE / f"{key}.npy", x[keep])
                pd.DataFrame({"channel": cols, "group": groups}).to_csv(
                    CACHE / f"{key}.csv", index=False
                )
                del df, x
    outputs = {
        "files": (files, "release file start end step_s rows dimensions events positive retained"),
        "events": (events, "release file event begin stop length first last targets"),
    }
    for name, (rows, columns) in outputs.items():
        frame = pd.DataFrame(rows, columns=columns.split())
        frame.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(DATA / "hai.zip") as archive:
        prepare(archive)
