# Alert suppression timers

Can a flag from one process silence the first alert from another? This study
replays the same detector flags with a shared timer and with a timer per process.

## Try the five-second example

Use **Python 3.15.3** in a virtual environment on Windows, macOS or Linux.
Run from this folder. The example needs only NumPy. If it is already installed,
you can run the example offline.

```sh
python -m pip install --only-binary=:all: numpy==2.5.5
python -m pip check
python example.py
```

The pump fires at second 0. When the valve fires at second 1, only the separate
timer sends a message. At second 4, both sources fire together.

```text
shared: [1, 0, 0, 0, 1]
separate: [1, 1, 0, 0, 2]
```

To use your own flags, start with [example.py](example.py). The
[timer module](alert_timers.py) needs only NumPy.

## Replay the study

Install the remaining packages from prebuilt wheels. The replay uses the
[saved flags](inputs/flags/) offline and does not train the detectors.

```sh
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py
```

```text
HAI, 300-second quiet period, first minute
  Shared: 72/198 attacks, 511 messages outside attacks.
  Separate: 103/198 attacks, 1,106 messages outside attacks.
```

Separate timers generated first-minute target alerts for 31 more attacks and sent
595 more messages outside attacks. Of those extra messages, 477 came from
HAI 20.07. Check `tables/table-3-main.csv` in the printed results folder.

[Reading the results](docs/analysis.md) · [Training from measurements](docs/data.md#train-the-detectors) · [Citation](CITATION.cff)

The [MIT license](LICENSE) covers the original Python code. HAI-derived records
use CC BY-SA 4.0. BATADAL lists CC BY 4.0 alongside a rights notice. See the
[data notes](docs/data.md#sources-and-reuse) before reuse.
