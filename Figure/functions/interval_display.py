"""Readable axes when a few prediction intervals are very wide (EpICL) and markers for intervals cut at the axis edge.

The y range follows the 95 % intervals as before, but at most CAP_HIGH times the largest observed or predicted value
above zero and CAP_LOW times that value below zero. An interval that runs past the edge is drawn to the edge and
marked there with a small triangle. With the GPR intervals of the paper the cap is never reached (figures unchanged).
"""
from __future__ import annotations

import numpy as np

CAP_HIGH, CAP_LOW = 1.5, 0.5


def capped_range(points_max: float, interval_low: float, interval_high: float) -> tuple[float, float]:
    """(low, high) of the intervals, limited to [-CAP_LOW, CAP_HIGH] x points_max."""
    return max(float(interval_low), -CAP_LOW * float(points_max)), min(float(interval_high), CAP_HIGH * float(points_max))


def mark_cut_intervals(axis, x, lower, upper, color="0.55") -> int:
    """Triangles at the axis edge for intervals that extend beyond the current y limits; returns their number."""
    x, lower, upper = (np.asarray(v, dtype=float) for v in (x, lower, upper))
    low, high = axis.get_ylim()
    for mask, edge, marker in ((upper > high, high, "^"), (lower < low, low, "v")):
        if mask.any():
            axis.scatter(x[mask], np.full(int(mask.sum()), edge), marker=marker, s=10, color=color, linewidths=0,
                         clip_on=False, zorder=2)
    return int((upper > high).sum() + (lower < low).sum())
