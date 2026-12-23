"""Accuracy and interval metrics shared by the model scripts, flowpcn.gpr and the figure helpers.

All residuals are predicted - observed. The 95 % interval of the GPR in the paper is mean +- 1.96 SD (Z95_ROUNDED);
some EpICL/GPR comparison scripts use the exact normal quantile (Z95). Both constants live here so a script states
which one it uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

Z95_ROUNDED = 1.96                    # paper convention for GPR intervals: mean +- 1.96 SD
Z95 = float(stats.norm.ppf(0.975))    # exact normal 97.5 % quantile (1.959964...)


def _arrays(observed, predicted):
    return np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)


def rmse(observed, predicted) -> float:
    y, p = _arrays(observed, predicted)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(observed, predicted) -> float:
    y, p = _arrays(observed, predicted)
    return float(np.mean(np.abs(p - y)))


def bias(observed, predicted) -> float:
    """Mean of predicted - observed (negative = underprediction)."""
    y, p = _arrays(observed, predicted)
    return float(np.mean(p - y))


def pearson_r(observed, predicted) -> float:
    """Pearson correlation; NaN when either side is constant or has fewer than two values."""
    y, p = _arrays(observed, predicted)
    if len(y) < 2 or not np.std(y) or not np.std(p):
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def r2(observed, predicted) -> float:
    """1 - SSE / SST around the mean of the observed values; NaN when the observed values are constant."""
    y, p = _arrays(observed, predicted)
    sst = float(np.sum((y - y.mean()) ** 2))
    return float(1 - np.sum((p - y) ** 2) / sst) if sst > 0 else np.nan


def gaussian_interval(predicted, sd, z: float = Z95_ROUNDED):
    """(lower, upper) = predicted -/+ z x SD."""
    p, s = np.asarray(predicted, dtype=float), np.asarray(sd, dtype=float)
    return p - z * s, p + z * s


def interval_coverage(observed, lower, upper) -> float:
    """Share of observed values inside [lower, upper] (bounds included)."""
    y = np.asarray(observed, dtype=float)
    return float(np.mean((y >= np.asarray(lower, dtype=float)) & (y <= np.asarray(upper, dtype=float))))


def mean_interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def metrics_by_time_window(table: pd.DataFrame, label: str, *, window_column: str = "time_window") -> list[dict]:
    """Rows model, window, n, pearson_r, mae, rmse, bias for all samples and for each time window (ML/01, ML/02)."""
    rows = []
    for window, part in [("all", table)] + list(table.groupby(window_column)):
        rows.append({"model": label, "window": window, "n": len(part),
                     "pearson_r": pearson_r(part["observed"], part["predicted"]),
                     "mae": mae(part["observed"], part["predicted"]), "rmse": rmse(part["observed"], part["predicted"]),
                     "bias": bias(part["observed"], part["predicted"])})
    return rows
