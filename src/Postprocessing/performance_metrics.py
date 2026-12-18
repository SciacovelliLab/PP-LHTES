"""
Performance metrics of a simulated time series: the time at which it
crosses a threshold (e.g. the charging/discharging time from the SoC).
"""

import numpy as np


def time_to_threshold(t, values, threshold):
    """First time a monotone-ish series crosses `threshold`.

    The crossing direction is taken from the starting value: a series that
    starts below `threshold` (charging) is searched for `values >= threshold`,
    one that starts above (discharging) for `values <= threshold`. The time is
    linearly interpolated between the two bracketing samples.

    Args:
        t (array-like): Times, ascending.
        values (array-like): Series sampled at `t`, e.g. the SoC.
        threshold (float): Level to reach.

    Returns:
        float: Crossing time, in the units of `t`; `nan` if the series never
        reaches `threshold` within the simulated time.
    """
    t = np.asarray(t, dtype=float)
    values = np.asarray(values, dtype=float)

    rising = values[0] < threshold
    reached = values >= threshold if rising else values <= threshold
    if not reached.any():
        return np.nan

    k = int(np.argmax(reached))
    if k == 0:
        return float(t[0])

    v0, v1 = values[k - 1], values[k]
    fraction = (threshold - v0) / (v1 - v0)
    return float(t[k - 1] + fraction * (t[k] - t[k - 1]))
