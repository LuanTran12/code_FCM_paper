"""Feature extraction for Gaussian process regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from .calibration import convert_events_to_dna, convert_mean_fluorescence

DNA_FEATURES = [
    "Mean_MFI_equivalent_Mbp",
    "Median_MFI_equivalent_Mbp",
    "distribution_Median_DNA_Mbp",
    "distribution_Mean_DNA_Mbp",
    "distribution_CV_DNA_Mbp",
    "distribution_IQR_DNA_Mbp",
    "distribution_P10_DNA_Mbp",
    "distribution_P90_DNA_Mbp",
    "distribution_Skewness_DNA_Mbp",
    "distribution_Kurtosis_DNA_Mbp",
    "Fraction_CE1",
    "Fraction_CE4",
    "Fraction_CE8",
]
SCATTER_FEATURES = [
    "SSC_FSC_ratio_IQR_raw",
    "SSC_FSC_ratio_P10_raw",
    "SSC_FSC_ratio_P90_raw",
    "SSC_mean_raw",
    "SSC_CV_raw",
    "SSC_IQR_raw",
    "SSC_P90_raw",
]


def extract_dna_features_from_values(fluorescence, calibration: dict) -> dict[str, float]:
    """Calculate the 13 DNA features used in Methods: Feature extraction."""
    values = np.asarray(fluorescence, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError("At least one positive fluorescence event is required.")
    dna = convert_events_to_dna(values, calibration)
    dna_mean = float(np.mean(dna))
    dna_sd = float(np.std(dna, ddof=1)) if dna.size > 1 else 0.0
    edges = np.asarray(calibration["bin_edges"], dtype=float)
    counts = np.histogram(values, bins=edges)[0].astype(float)
    fractions = counts / counts.sum()
    return {
        "Mean_MFI_equivalent_Mbp": convert_mean_fluorescence(float(np.mean(values)), calibration),
        "Median_MFI_equivalent_Mbp": convert_mean_fluorescence(float(np.median(values)), calibration),
        "distribution_Median_DNA_Mbp": float(np.median(dna)),
        "distribution_Mean_DNA_Mbp": dna_mean,
        "distribution_CV_DNA_Mbp": dna_sd / dna_mean,
        "distribution_IQR_DNA_Mbp": float(np.percentile(dna, 75) - np.percentile(dna, 25)),
        "distribution_P10_DNA_Mbp": float(np.percentile(dna, 10)),
        "distribution_P90_DNA_Mbp": float(np.percentile(dna, 90)),
        "distribution_Skewness_DNA_Mbp": float(skew(dna, nan_policy="omit")),
        "distribution_Kurtosis_DNA_Mbp": float(kurtosis(dna, nan_policy="omit")),
        "Fraction_CE1": float(fractions[0]),
        "Fraction_CE4": float(fractions[2]),
        "Fraction_CE8": float(fractions[3]),
    }


def extract_dna_features(fcs_path, calibration: dict, strategy=None) -> dict[str, float]:
    """Gate an FCS file and calculate the 13 DNA features."""
    from .gating import gated_draq5_values

    values, _ = gated_draq5_values(fcs_path, strategy=strategy)
    return extract_dna_features_from_values(values, calibration)


def _summary(values, prefix: str) -> dict[str, float]:
    series = pd.Series(np.asarray(values, dtype=float)).replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        return {f"{prefix}_mean_raw": 0.0, f"{prefix}_CV_raw": 0.0, f"{prefix}_IQR_raw": 0.0,
                f"{prefix}_P10_raw": 0.0, f"{prefix}_P90_raw": 0.0}
    mean = float(series.mean())
    return {
        f"{prefix}_mean_raw": mean,
        f"{prefix}_CV_raw": float(series.std() / mean) if mean != 0 else 0.0,
        f"{prefix}_IQR_raw": float(series.quantile(0.75) - series.quantile(0.25)),
        f"{prefix}_P10_raw": float(series.quantile(0.10)),
        f"{prefix}_P90_raw": float(series.quantile(0.90)),
    }


def extract_scatter_features_from_values(fsc, ssc) -> dict[str, float]:
    """Calculate the seven FSC/SSC features used in Methods: Feature extraction."""
    fsc = np.asarray(fsc, dtype=float)
    ssc = np.asarray(ssc, dtype=float)
    if fsc.shape != ssc.shape:
        raise ValueError("FSC and SSC arrays must have equal shape.")
    ratio = np.divide(ssc, fsc, out=np.full_like(ssc, np.nan), where=fsc != 0)
    all_features = {**_summary(ratio, "SSC_FSC_ratio"), **_summary(ssc, "SSC")}
    return {name: float(all_features[name]) for name in SCATTER_FEATURES}


def extract_scatter_features(
    fcs_path,
    strategy=None,
    *,
    noise_gate: str = "syto9_and_pi",
) -> dict[str, float]:
    """Gate an FCS file and calculate the seven scatter features.

    Use ``noise_gate="pi_only"`` only when SYTO9 is unavailable.
    """
    from .gating import gated_pisyto9_scatter

    fsc, ssc, _ = gated_pisyto9_scatter(
        fcs_path, strategy=strategy, noise_gate=noise_gate
    )
    return extract_scatter_features_from_values(fsc, ssc)


def add_backward_log_growth_rate(
    data: pd.DataFrame,
    *,
    group_column: str,
    time_column: str,
    concentration_column: str,
    output_column: str = "growth_rate_h_inv",
    first_value: float | None = 0.0,
) -> pd.DataFrame:
    """Calculate ln(Ct/Cprevious)/(t-tprevious) within each cultivation.

    By default, the first observation in each cultivation is assigned 0.0, as
    in the manuscript workflow. Pass ``first_value=None`` to leave it missing.
    """
    result = data.copy()
    result[time_column] = pd.to_numeric(result[time_column], errors="coerce")
    result[concentration_column] = pd.to_numeric(result[concentration_column], errors="coerce")
    result = result.sort_values([group_column, time_column]).copy()
    previous_time = result.groupby(group_column)[time_column].shift(1)
    previous_concentration = result.groupby(group_column)[concentration_column].shift(1)
    delta_time = result[time_column] - previous_time
    valid = result[concentration_column].gt(0) & previous_concentration.gt(0) & delta_time.gt(0)
    result[output_column] = np.nan
    result.loc[valid, output_column] = (
        np.log(result.loc[valid, concentration_column] / previous_concentration.loc[valid])
        / delta_time.loc[valid]
    )
    if first_value is not None:
        first = result.groupby(group_column).cumcount().eq(0)
        result.loc[first, output_column] = float(first_value)
    return result


def average_replicate_features(feature_rows) -> dict[str, float]:
    """Mean of each feature over technical replicate files of one sample (list of feature dictionaries)."""
    table = pd.DataFrame(list(feature_rows))
    return {column: float(table[column].mean()) for column in table.columns}
