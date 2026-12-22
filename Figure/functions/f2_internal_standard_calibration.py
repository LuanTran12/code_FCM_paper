"""Internal DNA standard calibration for Figure 2B using the gated DRAQ5 signals."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

from f2_gating import gated_draq5_values

ECOLI_CHROMOSOME_MBP = 4.56
CHROMOSOME_EQUIVALENTS = np.array([1.0, 2.0, 4.0, 8.0])
CALIBRATION_DNA_MBP = ECOLI_CHROMOSOME_MBP * CHROMOSOME_EQUIVALENTS

# Bins used in the bioreactor workflow (6.8, 13.6 and 27.2 Mbp category boundaries).
DNA_BIN_EDGES_MBP = np.array([0.0, 6.8, 13.6, 27.2, np.inf])
DNA_BIN_COLUMNS = tuple(f"DNA_bin_{index}_fraction" for index in range(1, 5))


def natural_sort_key(value) -> list:
    """Return a natural numeric aware filename sort key."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(value))]


def _detect_internal_standard_peaks(fcs_path, bandwidth=0.06, prominence_fraction=0.05, minimum_peak_distance=40):
    """Return the median signals of the 1C, 2C, 4C, and 8C peaks."""
    values = gated_draq5_values(fcs_path, use_normalized_signal=False)
    if values.size < 20:
        return None
    log_values = np.log10(values)
    grid = np.linspace(log_values.min(), log_values.max(), 1200)
    density = gaussian_kde(log_values, bw_method=bandwidth)(grid)
    peaks, _ = find_peaks(density, prominence=prominence_fraction * density.max(), distance=minimum_peak_distance)
    if peaks.size < 4:
        return None
    selected = np.sort(peaks[np.argsort(density[peaks])[-4:]])
    valley_indices = [left + np.argmin(density[left: right + 1]) for left, right in zip(selected[:-1], selected[1:])]
    cutoffs = 10 ** grid[np.asarray(valley_indices)]
    medians = []
    for index in range(4):
        if index == 0:
            region = values <= cutoffs[0]
        elif index == 3:
            region = values > cutoffs[-1]
        else:
            region = (values > cutoffs[index - 1]) & (values <= cutoffs[index])
        region_values = values[region]
        if region_values.size == 0:
            return None
        low, high = np.percentile(region_values, [10, 90])
        trimmed = region_values[(region_values >= low) & (region_values <= high)]
        if trimmed.size == 0:
            return None
        medians.append(float(np.median(trimmed)))
    return np.asarray(medians)


def build_internal_standard_calibration(calibration_dir) -> dict:
    """Fit log10(signal) against log10(DNA Mbp) using all valid standards of one calibration set."""
    calibration_dir = Path(calibration_dir)
    calibration_files = sorted(calibration_dir.glob("*.fcs"), key=natural_sort_key)
    if not calibration_files:
        raise FileNotFoundError(f"No calibration FCS files found in {calibration_dir}")
    records = []
    for fcs_path in calibration_files:
        peaks = _detect_internal_standard_peaks(fcs_path)
        if peaks is not None:
            records.append({"calibration_file": fcs_path.name,
                            **{f"peak_{int(c)}C": value for c, value in zip(CHROMOSOME_EQUIVALENTS, peaks)}})
    if not records:
        raise ValueError(f"No four peak internal standards could be resolved in {calibration_dir}")
    calibration_frame = pd.DataFrame(records)
    peak_columns = [f"peak_{int(c)}C" for c in CHROMOSOME_EQUIVALENTS]
    median_peaks = calibration_frame[peak_columns].median().to_numpy(dtype=float)
    slope, intercept = np.polyfit(np.log10(CALIBRATION_DNA_MBP), np.log10(median_peaks), 1)
    fitted = 10 ** (slope * np.log10(CALIBRATION_DNA_MBP) + intercept)
    return {"slope": float(slope), "intercept": float(intercept), "median_peaks": median_peaks,
            "fitted_peaks": fitted, "n_standard_files": len(records)}


def meanfi_to_total_dna_mbp(mean_mfi: float, calibration: dict) -> float:
    """Convert gated DRAQ5 MeanFI to DNA equivalent Mbp per cell."""
    if not np.isfinite(mean_mfi) or mean_mfi <= 0:
        return np.nan
    return float(10 ** ((np.log10(mean_mfi) - calibration["intercept"]) / calibration["slope"]))


def signal_to_total_dna_mbp(values, calibration: dict) -> np.ndarray:
    """Convert positive event level DRAQ5 signals to DNA equivalent Mbp."""
    values = np.asarray(values, dtype=float)
    converted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values) & (values > 0)
    converted[valid] = 10 ** ((np.log10(values[valid]) - calibration["intercept"]) / calibration["slope"])
    return converted
