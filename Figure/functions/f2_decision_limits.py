"""Control table, time matched operational threshold and copies needed for Figure 2C and 2D.

The thresholds are operational detection thresholds of the control background (mean + 1.645 SD of the
controls of the same hour, nominal one sided 95 % normal reference), not validated analytical limits of detection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTROL_NONE = "plasmid-free"
CONTROL_LOW_COPY = "low-copy control"
CONTROL_TYPES = (CONTROL_NONE, CONTROL_LOW_COPY)
TIME_POINTS = np.arange(1, 11, dtype=int)
DNA_COLUMN = "calibrated_total_DNA_Mbp"

SIZE_MAP_KBP = {
    "pUC19": 2.686,
    "6403bp": 6.403,
    "12433bp": 12.433,
    "18460bp": 18.460,
    "24627bp": 24.627,
}


def prepare_control_table(master_controls: pd.DataFrame) -> pd.DataFrame:
    """Use the continuous cultivation times and control labels in the flask master."""
    columns = ["sample_id", "construct_id", "biological_replicate", "control_identity", "time_h",
               "total_DNA_Mbp_per_cell_figure_pipeline"]
    return master_controls[columns].rename(columns={"total_DNA_Mbp_per_cell_figure_pipeline": DNA_COLUMN})


def time_matched_thresholds(controls: pd.DataFrame, sd_multiplier: float) -> pd.DataFrame:
    """Summarize the five control cultures at each hour using sample SD."""
    rows = []
    for time_h, group in controls.groupby("time_h", sort=True):
        values = group[DNA_COLUMN]
        mean, sd = values.mean(), values.std(ddof=1)
        rows.append({
            "time_h": time_h,
            "n_plasmid_free": int(group["control_identity"].eq(CONTROL_NONE).sum()),
            "n_low_copy": int(group["control_identity"].eq(CONTROL_LOW_COPY).sum()),
            "n": len(values),
            "background_mean_Mbp": mean,
            "background_sd_Mbp": sd,
            "threshold_sd_multiplier": sd_multiplier,
            "threshold_Mbp": mean + sd_multiplier * sd,
        })
    return pd.DataFrame(rows)


def analysis_controls(data: pd.DataFrame) -> pd.DataFrame:
    """Join the two plasmid free acquisition plates into three trajectories."""
    controls = data.loc[data["control_identity"].isin(CONTROL_TYPES)].copy()
    # Each plasmid-free replicate spans two plates. Both parts belong to the same culture.
    culture = ["control_identity", "biological_replicate"]
    controls["time_h"] = controls["time_h"].astype(int)
    if controls[DNA_COLUMN].isna().any():
        raise ValueError("Control DNA measurements must be complete.")
    if controls.duplicated([*culture, "time_h"]).any():
        raise ValueError("Duplicate control culture/time observations need auditing.")
    counts = controls.groupby("time_h").size()
    if not counts.reindex(TIME_POINTS, fill_value=0).eq(5).all():
        raise ValueError("Expected five independent control cultures at each time.")
    if controls.groupby(culture).ngroups != 5:
        raise ValueError("Expected three plasmid free plus two low copy trajectories.")
    return controls


def culture_bootstrap(controls: pd.DataFrame, *, iterations: int, seed: int) -> pd.DataFrame:
    """Return one row of hourly SDs per draw of three plasmid-free and two low-copy cultures."""
    rng = np.random.default_rng(seed)
    clusters = {pair: rows for pair, rows in controls.groupby(["control_identity", "biological_replicate"])}
    identities = {
        identity: controls.loc[controls.control_identity.eq(identity), "biological_replicate"].unique()
        for identity in CONTROL_TYPES}
    if [len(identities[identity]) for identity in CONTROL_TYPES] != [3, 2]:
        raise ValueError("Bootstrap requires three plasmid free and two low copy cultures.")
    frames = []
    for _ in range(iterations):
        selected = [(identity, cid) for identity in CONTROL_TYPES
                    for cid in rng.choice(identities[identity], size=len(identities[identity]), replace=True)]
        sample = pd.concat([clusters[cid] for cid in selected], ignore_index=True)
        hourly_sd = sample.groupby("time_h")[DNA_COLUMN].std(ddof=1)
        frames.append(hourly_sd)
    return pd.DataFrame(frames, columns=TIME_POINTS)


def exact_time_minimum_pcn(time_limits: pd.DataFrame, bootstrap: pd.DataFrame) -> pd.DataFrame:
    """Convert the hourly margin and its bootstrap interval to copies using exact construct sizes."""
    sizes = {
        "pUC19": SIZE_MAP_KBP["pUC19"],
        "6.4 kbp": SIZE_MAP_KBP["6403bp"],
        "12.4 kbp": SIZE_MAP_KBP["12433bp"],
        "18.5 kbp": SIZE_MAP_KBP["18460bp"],
        "24.6 kbp": SIZE_MAP_KBP["24627bp"],
    }
    if not time_limits.time_h.is_unique:
        raise ValueError("Expected one pooled control limit per hour.")
    rows = []
    for limit in time_limits.itertuples(index=False):
        margin = limit.threshold_sd_multiplier * limit.background_sd_Mbp
        resampled_margins = limit.threshold_sd_multiplier * bootstrap[limit.time_h].to_numpy(float)
        low, high = np.quantile(resampled_margins, [.025, .975])
        for construct, size_kbp in sizes.items():
            size_mbp = size_kbp / 1000.0
            rows.append({
                "time_h": limit.time_h, "construct": construct,
                "plasmid_size_kbp": size_kbp,
                "background_mean_Mbp": limit.background_mean_Mbp,
                "background_sd_Mbp": limit.background_sd_Mbp,
                "threshold_Mbp": limit.threshold_Mbp,
                "threshold_sd_multiplier": limit.threshold_sd_multiplier,
                "decision_margin_Mbp": margin,
                "minimum_detectable_PCN": margin / size_mbp,
                "minimum_detectable_PCN_lower": low / size_mbp,
                "minimum_detectable_PCN_upper": high / size_mbp,
                "bootstrap_iterations": len(resampled_margins),
                "bootstrap_unit": "whole control culture, stratified 3 plasmid-free + 2 low-copy",
            })
    return pd.DataFrame(rows)
