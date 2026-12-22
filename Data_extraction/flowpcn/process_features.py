"""Reactor process features and reactor growth rates (Methods: Feature extraction).

``online`` is a table with one row per online record and the columns ``time``
(h), ``OTR``, ``CTR``, ``Acid_volume``, ``Base_volume`` and ``Volume_R``.
Column names can be changed with the ``columns`` argument of
:func:`process_features_at_time`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_COLUMNS = {
    "time": "time",
    "otr": "OTR",
    "ctr": "CTR",
    "acid": "Acid_volume",
    "base": "Base_volume",
    "volume": "Volume_R",
}


def interp_online(online: pd.DataFrame, column: str, time_h: float, time_column: str = "time") -> float:
    """Linear interpolation of one online signal at ``time_h`` (np.interp, as in the reactor script)."""
    if column not in online.columns or time_column not in online.columns:
        return np.nan
    online_times = online[time_column].values
    if online_times.size == 0:
        return np.nan
    values = online[column].values
    if np.all(np.isnan(values)):
        return np.nan
    try:
        return float(np.interp(time_h, online_times, values))
    except Exception:
        return float(online.loc[(online[time_column] - time_h).abs().idxmin(), column])


def trendline_last_hour(
    online: pd.DataFrame, column: str, time_h: float, window_h: float = 1.0, time_column: str = "time"
) -> dict[str, float]:
    """OLS trend of an online signal in the closed window [time_h - window_h, time_h] (slope per hour)."""
    if column not in online.columns or time_column not in online.columns:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan, "n_points": 0}
    window = online[(online[time_column] >= (time_h - window_h)) & (online[time_column] <= time_h)][
        [time_column, column]
    ].dropna()
    if len(window) < 2:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan, "n_points": int(len(window))}
    slope, intercept, r_value, _, _ = stats.linregress(window[time_column], window[column])
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r_value**2), "n_points": int(len(window))}


def delta_last_hour(
    online: pd.DataFrame, column: str, time_h: float, window_h: float = 1.0, time_column: str = "time"
) -> float:
    """Last minus first value of a cumulative signal in the closed window [time_h - window_h, time_h]."""
    if column not in online.columns or time_column not in online.columns:
        return np.nan
    window = online[(online[time_column] >= (time_h - window_h)) & (online[time_column] <= time_h)][
        [time_column, column]
    ].dropna()
    if len(window) < 2:
        return np.nan
    return float(window[column].iloc[-1]) - float(window[column].iloc[0])


def process_features_at_time(
    online: pd.DataFrame, time_h: float, *, window_h: float = 1.0, columns: dict | None = None
) -> dict[str, float]:
    """Four process features of one sampling time.

    - ``trend_1h_OTR_slope`` and ``trend_1h_CTR_slope``: OLS slope of the oxygen and carbon transfer rate in the
      preceding hour (units of the rate per hour).
    - ``net_pH_control_rate``: (base added - acid added in the preceding hour) / reactor volume.
    - ``total_pH_control_intensity``: (base added + acid added in the preceding hour) / reactor volume.
    The reactor volume is the online volume interpolated at the sampling time.
    """
    c = {**DEFAULT_COLUMNS, **(columns or {})}
    t = c["time"]
    features = {
        "trend_1h_OTR_slope": trendline_last_hour(online, c["otr"], time_h, window_h, t)["slope"],
        "trend_1h_CTR_slope": trendline_last_hour(online, c["ctr"], time_h, window_h, t)["slope"],
    }
    acid = delta_last_hour(online, c["acid"], time_h, window_h, t)
    base = delta_last_hour(online, c["base"], time_h, window_h, t)
    volume = interp_online(online, c["volume"], time_h, t)
    if np.isfinite(acid) and np.isfinite(base):
        features["net_pH_control_rate"] = (base - acid) / volume
        if np.isfinite(volume) and volume != 0:
            features["total_pH_control_intensity"] = (acid + base) / volume
        else:
            features["total_pH_control_intensity"] = np.nan
    else:
        features["net_pH_control_rate"] = np.nan
        features["total_pH_control_intensity"] = np.nan
    return features


def reactor_growth_rates(
    offline: pd.DataFrame,
    online_by_run: dict[str, pd.DataFrame],
    *,
    run_column: str = "run_id",
    time_column: str = "time",
    od_column: str = "OD600",
    cells_column: str = "Cells [events/mL]",
    volume_column: str = "Volume_R",
    online_time_column: str = "time",
) -> pd.DataFrame:
    """Backward log growth rates of the reactor (OD600 and cell count) between consecutive samples.

    The absolute amount is the offline concentration times the online reactor volume interpolated at the sampling
    time; the rate is ln(amount_t / amount_previous) / (t - t_previous). The first sample of a run has no rate (NaN).
    Models use 0 for that value (see :func:`flowpcn.cohorts.reactor_cohort`).
    """
    frames = []
    for run, group in offline.groupby(run_column, sort=False):
        group = group.sort_values(time_column).copy()
        online = online_by_run[run]
        volume = np.array([interp_online(online, volume_column, t, online_time_column) for t in group[time_column]])
        for source, name in ((od_column, "growth_rate_OD600_h_inv"), (cells_column, "growth_rate_cell_count_h_inv")):
            amount = pd.to_numeric(group[source], errors="coerce").to_numpy(float) * volume
            amount = np.where(np.isfinite(amount) & np.isfinite(volume) & (volume > 0), amount, np.nan)
            rate = np.full(len(group), np.nan)
            t_values = group[time_column].to_numpy(float)
            for i in range(1, len(group)):
                dt = t_values[i] - t_values[i - 1]
                if np.isfinite(amount[i]) and np.isfinite(amount[i - 1]) and amount[i] > 0 and amount[i - 1] > 0 and dt > 0:
                    rate[i] = float(np.log(amount[i] / amount[i - 1]) / dt)
            group[name] = rate
        frames.append(group)
    return pd.concat(frames, ignore_index=True)
