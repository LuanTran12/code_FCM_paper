"""Flow cytometry data processing and chromosome-equivalent conversion."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde

CHROMOSOME_EQUIVALENT_MBP = 4.56
CALIBRATION_DNA_MBP = CHROMOSOME_EQUIVALENT_MBP * np.array([1.0, 2.0, 4.0, 8.0])


def detect_runout_peaks_from_values(
    fluorescence,
    *,
    bandwidth: float = 0.06,
    prominence_fraction: float = 0.05,
    minimum_peak_distance: int = 40,
    grid_size: int = 1200,
    trim_percentiles: tuple[float, float] = (10.0, 90.0),
) -> np.ndarray | None:
    """Detect four trimmed peak medians from positive fluorescence values."""
    values = np.asarray(fluorescence, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 20:
        return None
    log_values = np.log10(values)
    grid = np.linspace(log_values.min(), log_values.max(), grid_size)
    density = gaussian_kde(log_values, bw_method=bandwidth)(grid)
    peaks, _ = find_peaks(
        density,
        prominence=prominence_fraction * density.max(),
        distance=minimum_peak_distance,
    )
    if peaks.size < 4:
        return None
    selected = np.sort(peaks[np.argsort(density[peaks])[-4:]])
    valleys = [
        left + np.argmin(density[left : right + 1])
        for left, right in zip(selected[:-1], selected[1:])
    ]
    cutoffs = 10 ** grid[np.asarray(valleys)]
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
        low, high = np.percentile(region_values, trim_percentiles)
        trimmed = region_values[(region_values >= low) & (region_values <= high)]
        if trimmed.size == 0:
            return None
        medians.append(float(np.median(trimmed)))
    return np.asarray(medians, dtype=float)


def detect_runout_peaks(fcs_path: str | Path, strategy=None, **kwargs) -> np.ndarray | None:
    """Detect the four run-out peaks in one FCS file."""
    from .gating import gated_draq5_values

    values, _ = gated_draq5_values(fcs_path, strategy=strategy)
    return detect_runout_peaks_from_values(values, **kwargs)


def fit_runout_calibration(
    peak_profiles: Iterable,
    *,
    dna_mbp=CALIBRATION_DNA_MBP,
) -> dict[str, float | int | np.ndarray]:
    """Fit log10 fluorescence against log10 DNA using complete four-peak profiles."""
    profiles = [np.asarray(profile, dtype=float) for profile in peak_profiles if profile is not None]
    if not profiles:
        raise ValueError("At least one complete four-peak profile is required.")
    matrix = np.vstack(profiles)
    if matrix.shape[1] != 4 or not np.isfinite(matrix).all() or (matrix <= 0).any():
        raise ValueError("Every profile must contain four positive finite peak medians.")
    dna_mbp = np.asarray(dna_mbp, dtype=float)
    median_peaks = np.median(matrix, axis=0)
    slope, intercept = np.polyfit(np.log10(dna_mbp), np.log10(median_peaks), 1)
    fitted = 10 ** (intercept + slope * np.log10(dna_mbp))
    inner_edges = np.sqrt(fitted[:-1] * fitted[1:])
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "median_peaks": median_peaks,
        "fitted_peaks": fitted,
        "bin_edges": np.asarray([-np.inf, *inner_edges, np.inf]),
        "valid_profile_count": int(len(profiles)),
    }


def fit_runout_calibration_from_files(fcs_paths: Iterable[str | Path], strategy=None) -> dict:
    """Detect complete profiles in FCS files and fit their median calibration."""
    paths = [Path(path) for path in fcs_paths]
    profiles = [detect_runout_peaks(path, strategy=strategy) for path in paths]
    complete = [profile for profile in profiles if profile is not None]
    result = fit_runout_calibration(complete)
    result["total_file_count"] = len(paths)
    return result


def convert_events_to_dna(fluorescence, calibration: dict) -> np.ndarray:
    """Convert positive event fluorescence to DNA content in Mbp cell-1."""
    values = np.asarray(fluorescence, dtype=float)
    converted = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values) & (values > 0)
    converted[valid] = 10 ** (
        (np.log10(values[valid]) - calibration["intercept"]) / calibration["slope"]
    )
    return converted


def convert_mean_fluorescence(mean_fluorescence: float, calibration: dict) -> float:
    """Convert a mean fluorescence value to DNA-equivalent Mbp cell-1."""
    if not np.isfinite(mean_fluorescence) or mean_fluorescence <= 0:
        return np.nan
    return float(convert_events_to_dna([mean_fluorescence], calibration)[0])
