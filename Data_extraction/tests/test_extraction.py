from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flowpcn.calibration import fit_runout_calibration
from flowpcn.extraction import (
    add_growth_features,
    extract_sample_from_values,
    load_calibration,
    read_sample_manifest,
    save_calibration,
)
from flowpcn.features import DNA_FEATURES, SCATTER_FEATURES


def synthetic_calibration():
    dna = np.array([4.56, 9.12, 18.24, 36.48])
    peaks = 10 ** (2.0 + 0.9 * np.log10(dna))
    return fit_runout_calibration([peaks, peaks * 1.01])


def test_calibration_json_round_trip(tmp_path):
    expected = synthetic_calibration()
    path = save_calibration(expected, tmp_path / "calibration.json")
    observed = load_calibration(path)
    assert "Infinity" not in path.read_text(encoding="utf-8")
    assert observed["slope"] == expected["slope"]
    assert observed["intercept"] == expected["intercept"]
    np.testing.assert_allclose(observed["bin_edges"], expected["bin_edges"])


def test_extract_sample_from_values_has_fixed_feature_space():
    calibration = synthetic_calibration()
    fluorescence = np.repeat(calibration["fitted_peaks"], 50)
    fsc = np.linspace(1000, 3000, fluorescence.size)
    ssc = 1.4 * fsc
    result = extract_sample_from_values(
        sample_id="sample_1",
        draq5_values=fluorescence,
        fsc_values=fsc,
        ssc_values=ssc,
        calibration=calibration,
        scatter_cell_count=len(fsc),
        scatter_volume_nl=10.0,
        dilution_correction=2.0,
    )
    assert set(DNA_FEATURES + SCATTER_FEATURES).issubset(result)
    assert result["cell_concentration_events_per_ml"] == len(fsc) / 10.0 * 1e6 * 2.0


def test_manifest_validation_and_relative_paths(tmp_path):
    manifest = tmp_path / "samples.csv"
    pd.DataFrame(
        {
            "sample_id": ["a"],
            "draq5_fcs": ["a_fixed.fcs"],
            "scatter_fcs": ["a_live.fcs"],
        }
    ).to_csv(manifest, index=False)
    result = read_sample_manifest(manifest)
    assert result.loc[0, "noise_gate"] == "syto9_and_pi"
    assert result.loc[0, "dilution_correction"] == 1.0
    assert result.loc[0, "draq5_fcs"] == str((tmp_path / "a_fixed.fcs").resolve())

    duplicate = pd.concat([result, result], ignore_index=True)
    duplicate[["sample_id", "draq5_fcs", "scatter_fcs"]].to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="unique"):
        read_sample_manifest(manifest)


def test_add_growth_features():
    data = pd.DataFrame(
        {
            "run_id": ["r1", "r1", "r1"],
            "time_h": [0.0, 1.0, 2.0],
            "cell_concentration_events_per_ml": [1.0, np.e, np.e**3],
            "OD600": [2.0, 2.0 * np.e**0.5, 2.0 * np.e**1.5],
        }
    )
    result = add_growth_features(data)
    np.testing.assert_allclose(result["growth_rate_cell_count_h_inv"], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(result["growth_rate_OD600_h_inv"], [0.0, 0.5, 1.0])

