"""High-level, data-agnostic feature extraction workflows.

This module combines gating, calibration and feature extraction for single samples and manifests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .calibration import fit_runout_calibration_from_files
from .features import (
    DNA_FEATURES,
    SCATTER_FEATURES,
    add_backward_log_growth_rate,
    extract_dna_features_from_values,
    extract_scatter_features_from_values,
)
from .gating import cell_concentration, gated_draq5_values, gated_pisyto9_scatter

REQUIRED_MANIFEST_COLUMNS = ("sample_id", "draq5_fcs", "scatter_fcs")
VALID_NOISE_GATES = {"syto9_and_pi", "pi_only"}


def save_calibration(calibration: dict, path: str | Path) -> Path:
    """Save a fitted run-out calibration as portable JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in calibration.items()
    }
    # The outer histogram boundaries are infinite in memory. JSON has no
    # standard infinity literal, so store those two boundaries as null.
    if "bin_edges" in serializable:
        serializable["bin_edges"] = [
            None if not np.isfinite(value) else float(value)
            for value in serializable["bin_edges"]
        ]
    destination.write_text(
        json.dumps(serializable, indent=2, allow_nan=False), encoding="utf-8"
    )
    return destination


def load_calibration(path: str | Path) -> dict:
    """Load and validate a calibration saved by :func:`save_calibration`."""
    calibration = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"slope", "intercept", "bin_edges"}
    missing = sorted(required - set(calibration))
    if missing:
        raise ValueError(f"Calibration is missing required fields: {missing}.")
    raw_edges = calibration["bin_edges"]
    if len(raw_edges) != 5:
        raise ValueError("Calibration bin_edges must contain five boundaries.")
    calibration["bin_edges"] = np.asarray(
        [
            -np.inf if value is None and index == 0
            else np.inf if value is None and index == len(raw_edges) - 1
            else value
            for index, value in enumerate(raw_edges)
        ],
        dtype=float,
    )
    for key in ("median_peaks", "fitted_peaks"):
        if key in calibration:
            calibration[key] = np.asarray(calibration[key], dtype=float)
    if not np.isfinite([calibration["slope"], calibration["intercept"]]).all():
        raise ValueError("Calibration slope and intercept must be finite.")
    if calibration["slope"] <= 0:
        raise ValueError("Calibration slope must be positive.")
    if not (
        np.isneginf(calibration["bin_edges"][0])
        and np.isposinf(calibration["bin_edges"][-1])
        and np.isfinite(calibration["bin_edges"][1:-1]).all()
    ):
        raise ValueError("Calibration bin_edges must have finite inner boundaries.")
    return calibration


def fit_and_save_calibration(
    fcs_paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    strategy=None,
) -> dict:
    """Fit complete four-peak run-out profiles and save the calibration."""
    paths = [Path(path) for path in fcs_paths]
    if not paths:
        raise ValueError("At least one run-out FCS file is required.")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Run-out FCS files not found: {missing}")
    calibration = fit_runout_calibration_from_files(paths, strategy=strategy)
    save_calibration(calibration, output_path)
    return calibration


def extract_sample_from_values(
    *,
    sample_id: str,
    draq5_values,
    fsc_values,
    ssc_values,
    calibration: dict,
    scatter_cell_count: int | None = None,
    scatter_volume_nl: float | None = None,
    dilution_correction: float = 1.0,
) -> dict[str, object]:
    """Calculate the 20 fixed model features from already gated event arrays.

    This function is useful for testing or for instruments whose FCS files are
    gated outside this package. Cell concentration is included only when the
    gated count and acquisition volume are supplied.
    """
    if not str(sample_id).strip():
        raise ValueError("sample_id must be non-empty.")
    result: dict[str, object] = {
        "sample_id": str(sample_id),
        **extract_dna_features_from_values(draq5_values, calibration),
        **extract_scatter_features_from_values(fsc_values, ssc_values),
    }
    if scatter_cell_count is not None and scatter_volume_nl is not None:
        result["cell_concentration_events_per_ml"] = cell_concentration(
            scatter_cell_count,
            scatter_volume_nl,
            dilution_correction=dilution_correction,
        )
    else:
        result["cell_concentration_events_per_ml"] = np.nan
    return result


def extract_sample_from_files(
    *,
    sample_id: str,
    draq5_fcs: str | Path,
    scatter_fcs: str | Path,
    calibration: dict,
    noise_gate: str = "syto9_and_pi",
    dilution_correction: float = 1.0,
    draq5_strategy=None,
    scatter_strategy=None,
) -> dict[str, object]:
    """Gate one DRAQ5/PI-SYTO9 file pair and return one traceable feature row."""
    if noise_gate not in VALID_NOISE_GATES:
        raise ValueError(f"noise_gate must be one of {sorted(VALID_NOISE_GATES)}.")
    draq5_path, scatter_path = Path(draq5_fcs), Path(scatter_fcs)
    for label, path in (("DRAQ5", draq5_path), ("scatter", scatter_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} FCS file not found: {path}")

    dna_values, dna_metadata = gated_draq5_values(
        draq5_path, strategy=draq5_strategy
    )
    fsc, ssc, scatter_metadata = gated_pisyto9_scatter(
        scatter_path,
        strategy=scatter_strategy,
        noise_gate=noise_gate,
    )
    scatter_volume = float(scatter_metadata["volume_nl"])
    if not np.isfinite(scatter_volume) or scatter_volume <= 0:
        raise ValueError(
            f"Sample {sample_id!r} has no valid scatter acquisition volume; "
            "cell concentration cannot be calculated."
        )
    result = extract_sample_from_values(
        sample_id=sample_id,
        draq5_values=dna_values,
        fsc_values=fsc,
        ssc_values=ssc,
        calibration=calibration,
        scatter_cell_count=int(scatter_metadata["cell_count"]),
        scatter_volume_nl=scatter_volume,
        dilution_correction=dilution_correction,
    )
    return {
        "sample_id": str(sample_id),
        "draq5_fcs": str(draq5_path),
        "scatter_fcs": str(scatter_path),
        "noise_gate": noise_gate,
        "dilution_correction": float(dilution_correction),
        "draq5_bacteria_count": int(dna_metadata["cell_count"]),
        "draq5_positive_count": int(dna_metadata["positive_count"]),
        "draq5_volume_nl": float(dna_metadata["volume_nl"]),
        "scatter_bacteria_count": int(scatter_metadata["cell_count"]),
        "scatter_volume_nl": float(scatter_metadata["volume_nl"]),
        **{key: value for key, value in result.items() if key != "sample_id"},
    }


def read_sample_manifest(path: str | Path) -> pd.DataFrame:
    """Read and validate the sample-to-FCS mapping used for batch extraction."""
    manifest_path = Path(path)
    manifest = pd.read_csv(manifest_path)
    missing = sorted(set(REQUIRED_MANIFEST_COLUMNS) - set(manifest.columns))
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}.")
    if manifest["sample_id"].isna().any() or manifest["sample_id"].duplicated().any():
        raise ValueError("Manifest sample_id values must be present and unique.")
    if "noise_gate" not in manifest:
        manifest["noise_gate"] = "syto9_and_pi"
    manifest["noise_gate"] = manifest["noise_gate"].fillna("syto9_and_pi")
    invalid = sorted(set(manifest["noise_gate"]) - VALID_NOISE_GATES)
    if invalid:
        raise ValueError(f"Manifest contains invalid noise_gate values: {invalid}.")
    if "dilution_correction" not in manifest:
        manifest["dilution_correction"] = 1.0
    manifest["dilution_correction"] = pd.to_numeric(
        manifest["dilution_correction"], errors="raise"
    )
    if manifest["dilution_correction"].le(0).any():
        raise ValueError("Every dilution_correction must be positive.")

    for column in ("draq5_fcs", "scatter_fcs"):
        manifest[column] = manifest[column].map(
            lambda value: str(
                (manifest_path.parent / str(value)).resolve()
                if not Path(str(value)).is_absolute()
                else Path(str(value))
            )
        )
    return manifest


def extract_manifest(
    manifest: pd.DataFrame | str | Path,
    calibration: dict | str | Path,
    *,
    draq5_strategy=None,
    scatter_strategy=None,
) -> pd.DataFrame:
    """Extract one feature row per manifest sample, failing clearly on errors."""
    samples = read_sample_manifest(manifest) if isinstance(manifest, (str, Path)) else manifest.copy()
    fitted = load_calibration(calibration) if isinstance(calibration, (str, Path)) else calibration
    rows = []
    for sample in samples.itertuples(index=False):
        rows.append(
            extract_sample_from_files(
                sample_id=sample.sample_id,
                draq5_fcs=sample.draq5_fcs,
                scatter_fcs=sample.scatter_fcs,
                calibration=fitted,
                noise_gate=sample.noise_gate,
                dilution_correction=float(sample.dilution_correction),
                draq5_strategy=draq5_strategy,
                scatter_strategy=scatter_strategy,
            )
        )
    columns = [
        "sample_id",
        "draq5_fcs",
        "scatter_fcs",
        "noise_gate",
        "dilution_correction",
        "draq5_bacteria_count",
        "draq5_positive_count",
        "draq5_volume_nl",
        "scatter_bacteria_count",
        "scatter_volume_nl",
        "cell_concentration_events_per_ml",
        *DNA_FEATURES,
        *SCATTER_FEATURES,
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def add_growth_features(
    data: pd.DataFrame,
    *,
    group_column: str = "run_id",
    time_column: str = "time_h",
    cell_concentration_column: str = "cell_concentration_events_per_ml",
    od_column: str = "OD600",
) -> pd.DataFrame:
    """Add the two backward log growth rates used by the fixed GPR models."""
    result = add_backward_log_growth_rate(
        data,
        group_column=group_column,
        time_column=time_column,
        concentration_column=cell_concentration_column,
        output_column="growth_rate_cell_count_h_inv",
    )
    result = add_backward_log_growth_rate(
        result,
        group_column=group_column,
        time_column=time_column,
        concentration_column=od_column,
        output_column="growth_rate_OD600_h_inv",
    )
    return result

