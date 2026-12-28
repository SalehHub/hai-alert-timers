"""Exploratory grouped notifications with a periodic check. No product emulation."""

import numpy as np

from alert_timers import SEPARATE, replay


def periodic(f, gap, interval, close_at_check=False):
    """Return source activation time, scheduled send time and newly active bits.

    Open the group at the first active sample after a quiet period. A process
    becomes newly active after its own quiet period, even inside an open group.
    Send at opening, then batch subsequent activations through each check tick,
    inclusive. A check need not see a continuing flag. Ticks stop at the end of
    the file. An interval no longer than the quiet period precludes carry-over
    of a pending activation to the next episode. With close_at_check, the
    group can expire only at a check whose tick and preceding gap ticks
    are all inactive.
    """
    if not 1 <= interval <= gap:
        raise ValueError("The scheduling interval must be between one tick and the quiet period.")
    t = np.flatnonzero(f)
    active = f[t]
    opening = np.diff(t, prepend=-1 - gap) > gap
    if close_at_check and t.size:
        # Only a gap long enough for the original rule can end a group.
        # The first scheduled opportunity strictly after the final flag
        # plus gap must also precede the new activation.
        anchor = t[0]
        for i in np.flatnonzero(opening)[1:]:
            eligible = t[i - 1] + gap + 1
            close = eligible + (anchor - eligible) % interval
            opening[i] = close < t[i]
            if opening[i]:
                anchor = t[i]
    origin = np.maximum.accumulate(np.where(opening, t, 0))
    changes, _ = replay(t, active, SEPARATE, gap, "quiet")
    pos = np.flatnonzero(changes)
    queued = t[pos]
    sent = queued + (origin[pos] - queued) % interval
    valid = sent < len(f)
    return queued[valid], sent[valid], changes[pos][valid]
