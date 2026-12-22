"""Model cohorts and fixed feature lists of the flask model (V04.1) and the reactor model (V04).

Methods: Machine learning. Functions take the sample table as argument and return the rows that enter the models.
The frozen feature lists and GPR settings are in the JSON config (see ``load_config``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_config(path) -> dict:
    """Read the frozen feature lists and GPR settings (JSON)."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def flask_feature_list(config: dict) -> list[str]:
    """The 23 flask predictors: 7 scatter, 13 DRAQ5, 2 growth rates, plasmid size [kbp]."""
    return config["scatter"] + config["dna"] + config["biomass"] + config["flask_context"]


def reactor_feature_list(config: dict) -> list[str]:
    """The 26 reactor predictors: 7 scatter, 13 DRAQ5, 2 growth rates, 4 process features."""
    return config["scatter"] + config["dna"] + config["biomass"] + config["reactor_process"]


def backward_log_rate(frame: pd.DataFrame, value: str, group_column: str = "group_id", time_column: str = "time_h"):
    """ln(value_t / value_previous) / (t - t_previous) within each group; the first value of a group is 0."""
    previous = frame.groupby(group_column, sort=False)[value].shift(1)
    previous_time = frame.groupby(group_column, sort=False)[time_column].shift(1)
    rate = np.log(frame[value] / previous) / (frame[time_column] - previous_time)
    rate.loc[previous.isna()] = 0.0
    return rate


def eligibility(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Inclusion decision of every row: group and time present, target positive and finite, all features finite."""
    audit = data[["sample_id", "group_id", "time_h", "target_pcn"]].copy()
    feature_valid = np.isfinite(data[features].to_numpy(float))
    audit["missing_or_nonfinite_features"] = [";".join(np.asarray(features)[~row]) for row in feature_valid]
    audit["reason"] = [
        ";".join(reason for reason, bad in [
            ("missing_cultivation", pd.isna(group)),
            ("missing_time", not np.isfinite(time)),
            ("nonpositive_or_nonfinite_target", not np.isfinite(target) or target <= 0),
            ("incomplete_features", not valid.all()),
        ] if bad)
        for group, time, target, valid in zip(data.group_id, data.time_h, data.target_pcn, feature_valid)]
    audit["included"] = audit.reason.eq("")
    return audit


def flask_cohort(table: pd.DataFrame, config: dict, *, expected_rows: int | None = None):
    """Flask V04.1 cohort. ``table`` needs run_id, time_h, qpcr_pcn, plasmid_size_bp, the scatter and DRAQ5 features,
    offline_Cells_events_per_ml and offline_OD600. Both growth rates are recomputed as backward log ratios on the
    nominal time_h (first sample of a cultivation = 0). Returns (cohort, eligibility table, feature list)."""
    features = flask_feature_list(config)
    data = table.rename(columns={"run_id": "group_id"}).copy()
    data["plasmid_size_kbp"] = pd.to_numeric(data["plasmid_size_bp"], errors="coerce") / 1000
    data["target_pcn"] = pd.to_numeric(data["qpcr_pcn"], errors="coerce")
    for column in [*features, "time_h", "offline_Cells_events_per_ml", "offline_OD600"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.sort_values(["group_id", "time_h"]).reset_index(drop=True)
    data["growth_rate_cell_count_h_inv"] = backward_log_rate(data, "offline_Cells_events_per_ml")
    data["growth_rate_OD600_h_inv"] = backward_log_rate(data, "offline_OD600")
    data["time_window"] = np.where(data["time_h"].lt(6), "before 6 h", "from 6 h")
    audit = eligibility(data, features)
    data = data.loc[audit.included].sort_values(["group_id", "time_h"]).reset_index(drop=True)
    if expected_rows is not None and len(data) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} flask observations, found {len(data)}.")
    return data, audit, features


def reactor_cohort(table: pd.DataFrame, config: dict, *, expected_rows: int | None = None):
    """Reactor V04 cohort. ``table`` needs run_id, time_h, qpcr_pcn and the 26 features (growth rates and process
    features as calculated in flowpcn.process_features). A missing growth rate at the first observation of a run is
    set to 0. Returns (cohort, eligibility table, feature list)."""
    features = reactor_feature_list(config)
    data = table.copy()
    data["group_id"] = data.run_id.astype(str)
    data["time_h"] = pd.to_numeric(data.time_h, errors="coerce")
    data["target_pcn"] = pd.to_numeric(data.qpcr_pcn, errors="coerce")
    for column in features:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    first = data.time_h.eq(data.groupby("group_id").time_h.transform("min"))
    for column in config["biomass"]:
        data.loc[first & data[column].isna(), column] = 0.0
    audit = eligibility(data, features)
    data = data.loc[audit.included].copy()
    if expected_rows is not None and len(data) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} reactor observations, found {len(data)}.")
    if data.duplicated(["group_id", "time_h"]).any() or data.sample_id.duplicated().any():
        raise AssertionError("Reactor cohort keys must be unique.")
    return data, audit, features
