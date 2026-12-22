"""Intuitive data processing: excess DNA, decision threshold and copies per cell needed.

Methods: Intuitive data processing. The background is the DNA per cell of the plasmid-free and low-copy control
samples. All functions take tables or numbers as arguments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLD_SD_MULTIPLIER = 1.645  # nominal one sided 95 % normal reference; an operational, not a validated, limit


def background_by_time(
    controls: pd.DataFrame, *, time_column: str = "time_h", dna_column: str = "dna_mbp_per_cell"
) -> pd.DataFrame:
    """Mean, sample SD (ddof = 1) and n of the control DNA per cell [Mbp] at each time point."""
    rows = []
    for time_value, group in controls.groupby(time_column, sort=True):
        values = pd.to_numeric(group[dna_column], errors="coerce").dropna().to_numpy(float)
        if len(values) < 2:
            raise ValueError("At least two control observations are required at each time point.")
        rows.append({
            time_column: time_value,
            "n_controls": len(values),
            "background_mean_Mbp": float(np.mean(values)),
            "background_sd_Mbp": float(np.std(values, ddof=1)),
        })
    return pd.DataFrame(rows)


def decision_threshold(background: pd.DataFrame, *, sd_multiplier: float = THRESHOLD_SD_MULTIPLIER) -> pd.DataFrame:
    """Decision margin (multiplier x SD) and threshold (background mean + margin) at each time point."""
    result = background.copy()
    result["threshold_sd_multiplier"] = float(sd_multiplier)
    result["decision_margin_Mbp"] = sd_multiplier * result["background_sd_Mbp"]
    result["decision_threshold_Mbp"] = result["background_mean_Mbp"] + result["decision_margin_Mbp"]
    return result


def excess_dna(
    samples: pd.DataFrame,
    background: pd.DataFrame,
    *,
    time_column: str = "time_h",
    dna_column: str = "dna_mbp_per_cell",
) -> pd.DataFrame:
    """Excess DNA per cell [Mbp] = sample DNA minus the background mean at the same time point.

    If ``background`` carries ``decision_threshold_Mbp`` (see :func:`decision_threshold`) the column
    ``above_threshold`` is added.
    """
    result = samples.merge(background, on=time_column, how="left", validate="many_to_one")
    if result["background_mean_Mbp"].isna().any():
        raise ValueError("At least one sample has no background at its time point.")
    dna = pd.to_numeric(result[dna_column], errors="coerce")
    result["excess_DNA_Mbp_per_cell"] = dna - result["background_mean_Mbp"]
    if "decision_threshold_Mbp" in result:
        result["above_threshold"] = dna > result["decision_threshold_Mbp"]
    return result


def copies_needed(
    decision: pd.DataFrame, plasmid_sizes_kbp, *, time_column: str = "time_h"
) -> pd.DataFrame:
    """Plasmid copies per cell needed to exceed the threshold: decision margin / plasmid size [Mbp]."""
    rows = []
    for limit in decision.itertuples(index=False):
        for size_kbp in plasmid_sizes_kbp:
            size_mbp = float(size_kbp) / 1000.0
            if size_mbp <= 0:
                raise ValueError("Plasmid size must be positive.")
            rows.append({
                time_column: getattr(limit, time_column),
                "plasmid_size_kbp": float(size_kbp),
                "decision_margin_Mbp": float(limit.decision_margin_Mbp),
                "copies_per_cell_needed": float(limit.decision_margin_Mbp) / size_mbp,
            })
    return pd.DataFrame(rows)
