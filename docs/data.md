# Data and detector training

## Use the saved inputs

The [offline replay](../README.md#replay-the-study) starts from the
[detector timelines](../inputs/flags/). Each row gives a recording, model,
threshold code, source and active interval. Positions start at zero.
`begin` is included and `stop` is excluded. A source is silent outside its
listed intervals. Overlap means several sources were active together.

[Series metadata](../inputs/flags/series.csv) gives each recording's length and
warm-up. The threshold code `q` is the quantile multiplied by 10,000.
For example, `9990` means 0.999 in [the fitted parameters](../inputs/parameters.csv).
For HAI, the benchmark split uses the supplied training and test files after
the study exclusions. Files ending in `_ordered.csv` use the first retained
training file and only the test recordings that follow it.

## Train the detectors

Use the [full replay environment](../README.md#replay-the-study), curl
and about 5 GB of free disk space. The first command downloads missing files.
The second trains the detectors and replays their flags.

```sh
python -m study.get_data
python reproduce.py --raw
```

The default directory is `data/`. To reuse existing measurements, set
`IJIS_SOURCE_DATA` to the directory containing these four provider files.

| File | SHA-256 of the download used in the study |
|---|---|
| [hai.zip (version 10)](https://www.kaggle.com/datasets/icsdataset/hai-security-dataset/versions/10) | `0590d12d3baebc50517d838ae1a8c1bff87cfb9e7c1b291f5041071b26d75f8f` |
| [BATADAL_dataset03.csv](https://www.batadal.net/data/BATADAL_dataset03.csv) | `8ca6cb851242254d2605b5a53ba3ba5009e2213a545d65396615f1ce0b426e1b` |
| [BATADAL_dataset04.csv](https://www.batadal.net/data/BATADAL_dataset04.csv) | `4746beab2cfcdb5e68c7fa197a7522aecb70189d61dcc3eb1f870d2ce387068b` |
| [BATADAL_test_dataset.zip](https://www.batadal.net/data/BATADAL_test_dataset.zip) | `27e4a15eca583fca8bf133360866189f50af982899ad18b66dff70fb78d1a6fa` |

The first run writes the flags, parameters and additional analyses to
`results/raw/` and leaves the saved inputs intact. Expect the same 272 flag
sequences and the same counts as in the [offline replay](../README.md#replay-the-study).
The saved thresholds come from Windows 11 with Python 3.15.3. The last
digits can vary with the numerical library.

## Sources and reuse

**HAI.** Shin et al. released the [HAI recordings](https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737).
The [controller assignments](../inputs/labels/targets.csv) for 22.04 and 23.05
follow the [version 4.0 manual](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai_dataset_technical_details.pdf).
For 20.07 and 21.03, targets come from the process labels. The
[event mapping](../inputs/labels/manual.csv) relates study IDs to printed IDs.
The [per-process intervals](../inputs/labels/native_timing.csv) retain gaps
in the original labels. HAI-derived annotations, flags and records use
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**BATADAL.** Taormina et al. released the [competition data](https://www.batadal.net/data.html).
The [14 intervals](../inputs/labels/batadal.csv) transcribe the published
[training](https://www.batadal.net/images/Attacks_TrainingDataset2.png) and
[evaluation](https://www.batadal.net/images/Attacks_TestDataset.png) schedules.
Both endpoints in the schedules are included. We grouped the measurements by
level, flow, status and pressure and scored each group to obtain the flags.
The competition page displays both an
all-rights-reserved notice and a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
license. Check the provider's terms before redistributing derived records.

The [MIT license](../LICENSE) covers only the original Python code. Raw
measurements remain with the providers.
