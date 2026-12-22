"""Checks for the identifiers used by the manuscript figures."""

import pandas as pd
import pytest

from common.release_data import attach_reactor_observations
from Figure.functions.s1_calibration_workflow import load_calibration_master


def test_separate_profiles_on_same_day_and_batch():
    row = {"staining_workflow": "Fixed", "measurement_date": "2020-01-01", "stain_batch": 1}
    for ce in (1, 2, 4, 8):
        row[f"ce{ce}_dna_content_mbp"] = ce * 4.56
        row[f"ce{ce}_draq5_peak_median_au"] = ce * 100
    profiles = load_calibration_master(pd.DataFrame([row, row]))
    assert profiles.groupby("profile_id")["ce"].apply(list).to_dict() == {
        1: [1, 2, 4, 8], 2: [1, 2, 4, 8],
    }


def test_reactor_sample_order_and_repeated_predictions():
    reactor = pd.DataFrame({
        "sample_id": ["a", "b"], "run_id": ["r1", "r2"], "time_h": [1, 1],
        "experiment": ["experiment", "experiment"], "qpcr_pcn": [10, 20],
    })
    predictions = pd.DataFrame({
        "sample_id": ["b", "a", "b"], "group_id": ["r2", "r1", "r2"], "time_h": [1, 1, 1],
    })
    result = attach_reactor_observations(predictions, reactor)
    assert result["qpcr_pcn"].tolist() == [20, 10, 20]


@pytest.mark.parametrize("column, value", [("sample_id", "missing"), ("group_id", "r2"), ("time_h", 2)])
def test_reactor_sample_mismatch(column, value):
    reactor = pd.DataFrame([{
        "sample_id": "a", "run_id": "r1", "time_h": 1, "experiment": "experiment", "qpcr_pcn": 10,
    }])
    prediction = {"sample_id": "a", "group_id": "r1", "time_h": 1}
    prediction[column] = value
    with pytest.raises(ValueError):
        attach_reactor_observations(pd.DataFrame([prediction]), reactor)
