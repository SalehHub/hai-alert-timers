"""Store each continuous stretch of detector activity as a row in a CSV file."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from study.paths import RECORDS
from study.prepare import runs

SERIES = ["file", "model", "q", "ordered", "warm", "rows"]


def save_flags(folder: Path, release, ordered, warm, flags):
    """Write per-source intervals and return the lengths of the full recordings."""
    name = release + ("_ordered" if ordered else "")
    series = []
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["file", "model", "q", "source", "begin", "stop"])
        for key, mask in sorted(flags.items()):
            recording, model, quantile = key.rsplit("_", 2)
            series.append([recording, model, int(quantile), int(ordered), warm, len(mask)])
            for source in range(1, 5):
                active = (mask & (1 << (source - 1))) != 0
                for begin, stop in runs(active):
                    writer.writerow([recording, model, quantile, source, begin, stop])
    return series


def inputs(where=RECORDS / "flags"):
    """Yield complete timelines, including time before, between and after flags."""
    series = pd.read_csv(where / "series.csv")
    release = series.file.str.split("_").str[0]
    for (name, ordered), rows in series.groupby([release, "ordered"]):
        suffix = "_ordered" if ordered else ""
        spans = pd.read_csv(where / f"{name}{suffix}.csv")
        by_detector = spans.groupby(["file", "model", "q"], sort=False)
        for row in rows.itertuples(index=False):
            flags = np.zeros(row.rows, dtype=np.uint8)
            key = (row.file, row.model, row.q)
            if key in by_detector.indices:
                for span in by_detector.get_group(key).itertuples(index=False):
                    if not (1 <= span.source <= 4 and 0 <= span.begin < span.stop <= row.rows):
                        raise ValueError(f"Invalid source or interval in {key}")
                    # Simultaneous flags set different bits at the same tick.
                    flags[span.begin : span.stop] |= 1 << (span.source - 1)
            yield name, row.file, row.model, row.q, ordered, row.warm, flags


def primary_flags(where=RECORDS / "flags"):
    """Ridge flags at the 0.999 quantile under the benchmark split."""
    return {
        file: flags
        for _, file, model, q, ordered, _, flags in inputs(where)
        if model == "ridge" and q == 9990 and not ordered
    }
