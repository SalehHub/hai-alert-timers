"""A flag from the pump can silence the valve when they share a timer."""

from alert_timers import notifications

# One sample per second, with columns for the pump and valve.
flags = [
    [1, 0],
    [0, 1],
    [0, 0],
    [0, 0],
    [1, 1],
]

if __name__ == "__main__":
    for grouping in ("shared", "separate"):
        result = notifications(flags, gap=2, grouping=grouping)
        print(f"{grouping}: {result.counts.tolist()}")
