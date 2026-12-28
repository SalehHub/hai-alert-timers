"""Download the measurements used to train and evaluate the detectors."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from study.paths import DATA

HAI = "https://www.kaggle.com/api/v1/datasets/download/icsdataset/hai-security-dataset?datasetVersionNumber=10"
BATADAL = "https://www.batadal.net/data/"
SOURCES = {
    "hai.zip": HAI,
    "BATADAL_dataset03.csv": BATADAL + "BATADAL_dataset03.csv",
    "BATADAL_dataset04.csv": BATADAL + "BATADAL_dataset04.csv",
    "BATADAL_test_dataset.zip": BATADAL + "BATADAL_test_dataset.zip",
}


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = DATA / name
        if target.exists():
            continue
        print(f"Downloading {name}", flush=True)
        # An interrupted transfer should never look like a finished download.
        with TemporaryDirectory(dir=DATA) as folder:
            part = Path(folder) / name
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--retry",
                    "2",
                    "--output",
                    str(part),
                    url,
                ],
                check=True,
            )
            part.replace(target)
    print(f"Measurements in {DATA}")


if __name__ == "__main__":
    download()
