# Reading the results

## Follow one notification

[The example](../example.py) has one row per second and one column per source.
Replace its matrix with binary flags from up to eight sources. Keep silent rows
so time advances. Start a new replay for each recording.

The quiet timer restarts on every flag, including suppressed ones. With a gap
of 300, a flag 300 ticks later is suppressed and one 301 ticks later can send.
Set `policy="fixed"` to restart the timer only when a message is sent.
A shared message can name several sources.

In HAI recording `21.03_test2`, a water treatment flag 47 seconds before A206
suppressed a boiler message 15 seconds into the attack. The boiler's separate
timer could send. Starting the replay at the attack label would miss that history.

## Find a result

Each run creates a new folder under `results/`. The first two offline runs use
`replay/` and `replay-2/`. Runs from [original measurements](data.md) use `raw/`, then `raw-2/`.

| Question | File inside the run folder |
|---|---|
| How did the main counts vary by recording? | `summary/files_primary.csv` |
| Which target notifications did the shared timer suppress? | `witnesses.csv` |
| Which quiet periods gave a gain for each attack? | `intervals.csv` |
| What happens under the same message limit? | `diagnostics/limits.csv` |
| What if both periods are chosen on the preceding file? | `diagnostics/paired_rates.csv` |
| How often was the shared timer active outside attacks in the three later HAI releases? | `diagnostics/timer_occupancy.csv` |
| Where are the main tables and plots? | `tables/` and `figures/` |

Join rows on `file` and `event` together. In the [event list](../inputs/events.csv)
a target of `13` means P1 and P3. In the outputs, `site` denotes the shared
timer and `proc` the separate timers. A delay of −1 means no qualifying
message in the primary window. A period of −1 means no feasible setting.

HAI uses seconds. The first minute starts at the label and ends before second
60 or the end of the attack, whichever comes first. BATADAL uses hours and
counts any source over the whole attack. The records describe message generation.
They cannot establish delivery or operator response.

## Follow the code

[Preparation](../study/prepare.py) separates the labels from sensor values.
[Scoring](../study/score.py) fits the detectors. The [replay](../study/evaluate.py)
applies the timers before counting outcomes. The [summaries](../study/summarize.py)
pair the two settings on the same recordings. The [comparisons](../study/comparisons/)
explore timing, traffic limits, training choices and other policies.
