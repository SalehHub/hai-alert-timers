"""Replay the supplied detector flags or train the detectors on the original measurements."""

import argparse
import csv
import os
import subprocess
import sys
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

from study.get_data import SOURCES
from study.paths import DATA, ROOT


def new_folder(mode):
    """Keep each run separate, including when a researcher reruns it."""
    for number in count(1):
        name = mode if number == 1 else f"{mode}-{number}"
        folder = ROOT / "results" / name
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder


def analyze(folder, cache, raw, verbose):
    # Separate processes release the training matrices before the replay begins.
    env = dict(
        os.environ,
        IJIS_RUN_DIR=str(folder),
        IJIS_CACHE_DIR=cache,
        IJIS_RAW="1" if raw else "0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )

    def run(module, *args):
        if verbose:
            print(f"Running {module}", flush=True)
        subprocess.run(
            [sys.executable, "-m", f"study.{module}", *args],
            cwd=ROOT,
            env=env,
            check=True,
            stdout=None if verbose else subprocess.DEVNULL,
        )

    (folder / "diagnostics").mkdir()
    if raw:
        print("Training detectors on the original measurements...", flush=True)
        run("prepare")
        run("score")
        run("comparisons.channels")
        run("comparisons.scales")
        run("comparisons.arithmetic")

    print("Replaying the flags and comparing timer settings...", flush=True)
    run("evaluate")
    run("summarize")
    measurement_option = ["--raw"] if raw else []
    run("comparisons.diagnostics", *measurement_option)
    run("comparisons.transfer")
    run("comparisons.alternatives")
    run("comparisons.bounded")
    run("comparisons.manual")
    run("comparisons.endpoints")
    run("comparisons.frontier")
    run("comparisons.prelabel", *measurement_option)
    run("comparisons.forward")
    run("comparisons.intervals")
    print("Writing tables and figures...", flush=True)
    run("reporting.tables")
    run("reporting.figures")


def show_primary(folder):
    with (folder / "summary/files_primary.csv").open(encoding="utf-8", newline="") as f:
        files = list(csv.DictReader(f))

    def total(column):
        return sum(int(row[column]) for row in files)

    print("\nHAI, 300-second quiet period, first minute")
    for label, key in [("Shared", "site"), ("Separate", "proc")]:
        covered, outside = total(key + "_t"), total(key + "_out")
        print(f"  {label}: {covered}/{total('n')} attacks, {outside:,} messages outside attacks.")
    print(f"Results in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Train the detectors on the original measurements, then replay their flags.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print the output of each step.")
    parser.add_argument("--out", type=Path, help="Write results in a new folder at this path.")
    args = parser.parse_args()
    if args.raw and any(not (DATA / name).is_file() for name in SOURCES):
        parser.error(f"Missing measurements in {DATA}. See the data guide in docs/data.md.")
    if args.out:
        folder = args.out.resolve()
        if folder.exists():
            parser.error(f"Choose a new output folder. {folder} already exists.")
        folder.mkdir(parents=True)
    else:
        folder = new_folder("raw" if args.raw else "replay")
    with TemporaryDirectory() as cache:
        analyze(folder, cache, args.raw, args.verbose)
    show_primary(folder)


if __name__ == "__main__":
    main()
