"""Cohorts of the flask model (V04.1) and the reactor model (V04) from the released master tables.

The implementation is flowpcn.cohorts; this module only adds the structural checks of the released cohorts
(210 flask observations from 21 cultivations with nominal times 1 to 10 h, 122 reactor observations from 8 runs).
"""
import numpy as np

from flowpcn.cohorts import (  # noqa: F401
    flask_cohort, flask_feature_list, reactor_cohort, reactor_feature_list,
)


def load_flask_v04_1_cohort(flask_master, config):
    """210 observation flask cohort (growth rates recomputed, first sample of a cultivation = 0)."""
    data, audit, features = flask_cohort(flask_master, config, expected_rows=210)
    if data["group_id"].nunique() != 21:
        raise AssertionError("V04.1 must retain 210 observations from 21 cultivations.")
    if not data.groupby("group_id")["time_h"].apply(lambda x: set(x) == set(range(1, 11))).all():
        raise AssertionError("Every flask cultivation must contain nominal times 1 to 10 h.")
    if not np.isfinite(data[["target_pcn", *features]].to_numpy(float)).all():
        raise AssertionError("V04.1 contains non-finite model values.")
    return data, audit, features


def load_reactor_v04_cohort_from_release(reactor_master, config):
    """122 observation reactor cohort from 8 runs (first-sample growth rates = 0)."""
    data, audit, features = reactor_cohort(reactor_master, config, expected_rows=122)
    if data.group_id.nunique() != 8:
        raise AssertionError("Reactor V04 must contain 122 observations from eight runs.")
    return data, audit, features
