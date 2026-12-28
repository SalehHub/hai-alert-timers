"""Compare shared and per-source alert timers on a recorded sequence of flags."""

from operator import index
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Policy = Literal["quiet", "fixed"]

# The four study sources occupy the low four bits of each sample.
SEPARATE = (1, 2, 4, 8)
SHARED = (sum(SEPARATE),)


class Notifications(NamedTuple):
    """Sources named in a message and the number of messages at each tick."""

    sources: NDArray[np.bool_]
    counts: NDArray[np.uint8]


def notifications(
    flags: ArrayLike,
    gap: int,
    *,
    grouping: Literal["shared", "separate"] = "shared",
    policy: Policy = "quiet",
) -> Notifications:
    """Replay one recording, with one row per tick and one column per source.

    Pass a binary matrix with 1 to 8 columns. Keep silent rows, since they
    advance the clock. Each call starts with all timers ready.

    A quiet timer restarts on every flag. A fixed timer restarts only on a
    send. Either timer suppresses the next gap ticks, including the last.
    """
    flags = np.asarray(flags)
    if flags.ndim != 2 or not 1 <= flags.shape[1] <= 8:
        raise ValueError("Expected a ticks-by-sources matrix with 1 to 8 columns.")
    if flags.dtype.kind not in "biuf":
        raise ValueError(f"Expected a Boolean or numeric array, got dtype {flags.dtype}.")
    if not np.all((flags == 0) | (flags == 1)):
        raise ValueError("Each detector flag must be 0 or 1.")
    if grouping not in ("shared", "separate"):
        raise ValueError("grouping must be 'shared' or 'separate'.")

    bits = tuple(1 << i for i in range(flags.shape[1]))
    groups = (sum(bits),) if grouping == "shared" else bits
    masks = np.packbits(flags.astype(bool), axis=1, bitorder="little")[:, 0]
    ticks = np.flatnonzero(masks)

    # Keep the original tick numbers when skipping silent rows.
    sent, messages = replay(ticks, masks[ticks], groups, gap, policy)
    sources = np.zeros(flags.shape, dtype=bool)
    counts = np.zeros(len(flags), dtype=np.uint8)
    sources[ticks] = (sent[:, None] & np.asarray(bits, dtype=np.uint8)) != 0
    counts[ticks] = messages
    return Notifications(sources, counts)


def _clock(ticks, gap, policy):
    """Validate once per recording, before splitting its flags into groups."""
    if policy not in ("quiet", "fixed"):
        raise ValueError("policy must be 'quiet' or 'fixed'.")
    try:
        # Use a Python integer so adding a NumPy byte to a long tick cannot overflow.
        if isinstance(gap, (bool, np.bool_)):
            raise TypeError
        gap = index(gap)
    except TypeError:
        raise ValueError("gap must be an integer number of ticks.") from None
    if gap < 0:
        raise ValueError("gap cannot be negative.")
    ticks = np.asarray(ticks)
    if ticks.ndim != 1 or ticks.dtype.kind not in "iu":
        raise ValueError("Expected a vector of integer ticks.")
    if ticks.size and (ticks[0] < 0 or np.any(ticks[1:] <= ticks[:-1])):
        raise ValueError("Ticks must be nonnegative and strictly increasing.")
    return ticks, gap


def send_positions(times, gap, policy):
    """Indices of sends among the strictly increasing flag times of one group."""
    times, gap = _clock(times, gap, policy)
    return _send_positions(times, gap, policy)


def _send_positions(times, gap, policy):
    if not len(times) or gap == 0:
        return np.arange(len(times))
    if policy == "quiet":
        # The first flag always sends. Every later flag sees the preceding flag,
        # even if that preceding flag was itself suppressed.
        return np.r_[0, 1 + np.flatnonzero(np.diff(times) > gap)]

    accepted = []
    blocked_through = -1
    for position, tick in enumerate(times.tolist()):
        if tick > blocked_through:
            accepted.append(position)
            blocked_through = tick + gap
    return np.asarray(accepted, dtype=int)


def replay(ticks, active, groups, gap, policy):
    """Run the same timers directly on the study's sparse, byte-encoded flags.

    Supply one uint8 source mask for each strictly increasing tick. Each
    disjoint group mask owns one timer. Bits outside the groups are ignored.
    The source masks and message counts returned both align with ticks.
    """
    ticks, gap = _clock(ticks, gap, policy)
    active = np.asarray(active)
    if active.shape != ticks.shape or active.dtype != np.uint8:
        raise ValueError("Expected one uint8 source mask per tick.")
    sent = np.zeros(len(ticks), dtype=np.uint8)
    counts = np.zeros(len(ticks), dtype=np.uint8)
    assigned = 0
    for group in groups:
        group = index(group)
        if not 1 <= group <= 255 or assigned & group:
            raise ValueError("Groups must be disjoint, nonzero byte masks.")
        assigned |= group
        eligible = np.flatnonzero(active & group)
        rows = eligible[_send_positions(ticks[eligible], gap, policy)]
        sent[rows] |= active[rows] & group
        counts[rows] += 1
    if not assigned:
        raise ValueError("Specify at least one timer group.")
    return sent, counts
