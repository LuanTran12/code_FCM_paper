"""No look-ahead: a feature at time t may use only samples and online data up to t.

At-line prediction (the use case of the paper) must work with the data available at sampling time. If a feature used
later samples, a held-out run's early predictions would silently depend on its own future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flowpcn import cohorts as cohort_rules
from flowpcn.process_features import process_features_at_time, reactor_growth_rates


@pytest.mark.data
@pytest.mark.parametrize("cutoff", [3, 6, 9])
def test_flask_features_ignore_later_samples(flask_master, flask_cohort, gpr_config, cutoff):
    full, _, features = flask_cohort
    truncated, _, _ = cohort_rules.flask_cohort(flask_master.loc[flask_master["time_h"] <= cutoff], gpr_config)
    merged = truncated.merge(full, on="sample_id", suffixes=("", "_full"), validate="one_to_one")
    assert len(merged) == len(truncated) == int((full["time_h"] <= cutoff).sum())
    for feature in features:
        np.testing.assert_array_equal(merged[feature], merged[f"{feature}_full"], err_msg=feature)


@pytest.mark.data
@pytest.mark.parametrize("cutoff", [8, 14, 30])
def test_reactor_features_ignore_later_samples(reactor_master, reactor_cohort, gpr_config, cutoff):
    full, _, features = reactor_cohort
    truncated, _, _ = cohort_rules.reactor_cohort(reactor_master.loc[reactor_master["time_h"] <= cutoff], gpr_config)
    merged = truncated.merge(full, on="sample_id", suffixes=("", "_full"), validate="one_to_one")
    assert len(merged) == len(truncated) == int((full["time_h"] <= cutoff).sum())
    for feature in features:
        np.testing.assert_array_equal(merged[feature], merged[f"{feature}_full"], err_msg=feature)


def synthetic_online(seed=0):
    time = np.linspace(0, 6, 601)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"time": time, "OTR": 2.0 * time + rng.normal(0, 0.1, time.size),
                         "CTR": 1.0 + 0.5 * time, "Acid_volume": 0.1 * time, "Base_volume": 0.5 * time ** 1.2,
                         "Volume_R": 1.0 + 0.01 * time})


@pytest.mark.parametrize("t", [1.5, 3.0, 4.2])
def test_process_features_use_only_online_data_up_to_t(t):
    online = synthetic_online()
    changed = online.copy()
    after = changed["time"] > t
    changed.loc[after, ["OTR", "CTR", "Acid_volume", "Base_volume", "Volume_R"]] *= 7.0
    assert process_features_at_time(online, t) == process_features_at_time(changed, t)


def test_reactor_growth_rates_use_only_earlier_samples():
    online = synthetic_online()
    offline = pd.DataFrame({"run_id": ["a"] * 5, "time": [0.0, 1.0, 2.0, 3.0, 4.0],
                            "OD600": [1.0, 1.5, 2.4, 3.9, 6.0], "Cells [events/mL]": [1.0, 1.4, 2.1, 3.3, 5.2]})
    later_changed = offline.copy()
    later_changed.loc[later_changed["time"] > 2.0, ["OD600", "Cells [events/mL]"]] *= 3.0
    first = reactor_growth_rates(offline, {"a": online})
    second = reactor_growth_rates(later_changed, {"a": online})
    early = offline["time"] <= 2.0
    pd.testing.assert_frame_equal(first.loc[early], second.loc[early])
