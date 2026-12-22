from __future__ import annotations

import numpy as np
import pandas as pd

from flowpcn.gpr import add_intervals, grouped_gpr_predictions, prediction_statistics
from flowpcn.intuitive import background_by_time, copies_needed, decision_threshold, excess_dna
from flowpcn.process_features import process_features_at_time, reactor_growth_rates


def test_intuitive_data_processing():
    controls = pd.DataFrame({"time_h": [1, 1, 1, 2, 2, 2], "dna_mbp_per_cell": [4.0, 5.0, 6.0, 5.0, 6.0, 7.0]})
    background = decision_threshold(background_by_time(controls))
    assert np.allclose(background.background_mean_Mbp, [5.0, 6.0])
    assert np.allclose(background.background_sd_Mbp, [1.0, 1.0])
    assert np.allclose(background.decision_threshold_Mbp, [5.0 + 1.645, 6.0 + 1.645])
    samples = pd.DataFrame({"time_h": [1, 2], "dna_mbp_per_cell": [8.0, 6.5]})
    result = excess_dna(samples, background)
    assert np.allclose(result.excess_DNA_Mbp_per_cell, [3.0, 0.5])
    assert list(result.above_threshold) == [True, False]
    needed = copies_needed(background, [10.0])
    assert np.allclose(needed.copies_per_cell_needed, 1.645 / 0.010)


def test_process_features_and_reactor_growth():
    time = np.linspace(0, 3, 301)
    online = pd.DataFrame({"time": time, "OTR": 2.0 * time, "CTR": 1.0 + 0 * time,
                           "Acid_volume": 0.1 * time, "Base_volume": 0.5 * time, "Volume_R": 1.0 + 0 * time})
    features = process_features_at_time(online, 2.0)
    assert np.isclose(features["trend_1h_OTR_slope"], 2.0)
    assert np.isclose(features["trend_1h_CTR_slope"], 0.0, atol=1e-12)
    assert np.isclose(features["net_pH_control_rate"], 0.4)
    assert np.isclose(features["total_pH_control_intensity"], 0.6)
    offline = pd.DataFrame({"run_id": ["a"] * 3, "time": [0.0, 1.0, 2.0], "OD600": [1.0, np.e, np.e**3],
                            "Cells [events/mL]": [2.0, 2.0, 2.0]})
    rates = reactor_growth_rates(offline, {"a": online})
    assert np.isnan(rates["growth_rate_OD600_h_inv"].iloc[0])
    assert np.allclose(rates["growth_rate_OD600_h_inv"].iloc[1:], [1.0, 2.0])
    assert np.allclose(rates["growth_rate_cell_count_h_inv"].iloc[1:], [0.0, 0.0])


def test_grouped_gpr_holds_out_complete_groups():
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"group_id": np.repeat(list("abcd"), 6), "x1": rng.normal(size=24), "x2": rng.normal(size=24)})
    data["y"] = 3 + 2 * data.x1 + 0.1 * rng.normal(size=24)
    data["sample_id"] = np.arange(24)
    settings = {"optimizer_restarts": 1}
    predictions, audit = grouped_gpr_predictions(data, ["x1", "x2"], target="y", group_column="group_id",
                                                 model_settings=settings, metadata_columns=("sample_id",))
    assert len(predictions) == 24 and len(audit) == 4
    assert (predictions.group_id == predictions.held_out_group).all()
    assert audit.n_training.eq(18).all()
    statistics = prediction_statistics(add_intervals(predictions))
    assert statistics["pearson_r"] > 0.9 and statistics["n"] == 24
