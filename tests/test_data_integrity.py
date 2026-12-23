"""Released data and model cohorts: identity, scope, separation of flask and reactor, and known data problems.

Known problems are marked xfail(strict=True): the test documents the problem and turns into an "unexpected pass"
(a failure) once the data are corrected, so the marker must then be removed.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.release_data import RELEASE_ROOT

CODE_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.data

FORBIDDEN_FEATURE = re.compile(r"qpcr|pcn|yield|extract|final_|max_|calibration_|excess", re.IGNORECASE)


def test_masters_have_unique_sample_and_run_ids(flask_master, reactor_master):
    for table, rows in ((flask_master, 260), (reactor_master, 159)):
        assert len(table) == rows
        assert table["sample_id"].notna().all() and table["sample_id"].is_unique
        assert table["run_id"].notna().all()
        assert not table.duplicated(["run_id", "time_h"]).any()


def test_cohort_sizes_and_scope(flask_cohort, reactor_cohort):
    flask, _, flask_features = flask_cohort
    reactor, _, reactor_features = reactor_cohort
    assert (len(flask), flask["group_id"].nunique(), len(flask_features)) == (210, 21, 23)
    assert (len(reactor), reactor["group_id"].nunique(), len(reactor_features)) == (122, 8, 26)
    assert flask.groupby("group_id")["time_h"].apply(lambda t: sorted(t) == list(range(1, 11))).all()


def test_flask_cohort_contains_only_plasmid_bearing_cultures(flask_cohort):
    """The controls leave the cohort only because the master leaves their features blank; guard that explicitly."""
    flask = flask_cohort[0]
    assert flask["sample_type"].eq("plasmid-bearing").all()
    assert not flask["construct_id"].str.contains("no_plasmid|F_plasmid").any()


def test_every_excluded_row_has_a_reason(flask_cohort, reactor_cohort):
    for _, audit, _ in (flask_cohort, reactor_cohort):
        excluded = audit.loc[~audit["included"]]
        assert excluded["reason"].str.len().gt(0).all()
        assert audit.loc[audit["included"], "reason"].eq("").all()


def test_flask_and_reactor_share_no_sample_run_target_or_calibration(flask_master, reactor_master):
    """Codifies the 2026-12-23 split audit: nothing links a flask row to a reactor row."""
    assert not set(flask_master["sample_id"]) & set(reactor_master["sample_id"])
    assert not set(flask_master["run_id"]) & set(reactor_master["run_id"])
    flask_pcn = set(flask_master["qpcr_pcn"].dropna().round(9))
    reactor_pcn = set(reactor_master["qpcr_pcn"].dropna().round(9))
    assert not flask_pcn & reactor_pcn
    if "Calibration_fit_slope" in reactor_master:
        assert not set(flask_master["Calibration_fit_slope"].dropna().round(9)) & set(
            reactor_master["Calibration_fit_slope"].dropna().round(9))


def test_no_feature_is_named_after_the_target_or_a_lab_result(cohorts):
    for domain, (_, features) in cohorts.items():
        offending = [f for f in features if FORBIDDEN_FEATURE.search(f)]
        assert not offending, f"{domain}: target-like or lab-result features {offending}"


@pytest.mark.parametrize("domain", ["flask", "reactor"])
def test_no_feature_is_a_near_copy_of_the_target(cohorts, domain):
    data, features = cohorts[domain]
    corr = data[features].corrwith(data["target_pcn"]).abs()
    assert corr.max() < 0.99, corr.sort_values().tail(3).to_dict()


@pytest.mark.parametrize("domain", ["flask", "reactor"])
def test_no_feature_row_is_repeated_in_another_group(cohorts, domain):
    data, features = cohorts[domain]
    keys = data[features].round(12).astype(str).agg("|".join, axis=1)
    groups_per_key = data.groupby(keys)["group_id"].nunique()
    assert groups_per_key.max() == 1


def test_no_feature_row_is_shared_between_flask_and_reactor(cohorts):
    shared = [f for f in cohorts["flask"][1] if f in cohorts["reactor"][1]]
    flask_keys = set(cohorts["flask"][0][shared].round(12).astype(str).agg("|".join, axis=1))
    reactor_keys = set(cohorts["reactor"][0][shared].round(12).astype(str).agg("|".join, axis=1))
    assert not flask_keys & reactor_keys


def test_data_dictionary_describes_every_master_column(flask_master, reactor_master):
    """docs/data/data_dictionary.csv must list exactly the released columns (regenerate it with
    docs/data/make_data_dictionary.py when the release changes)."""
    from common.release_data import load_calibration

    dictionary = pd.read_csv(CODE_ROOT / "docs" / "data" / "data_dictionary.csv")
    for name, table in (("flask", flask_master), ("reactor", reactor_master), ("calibration", load_calibration())):
        listed = dictionary.loc[dictionary["table"].eq(f"{name}_master.xlsx"), "column"].tolist()
        assert listed == list(table.columns), name
    assert dictionary["description"].ne("to confirm").all()


def test_cohort_growth_rates_match_the_master(flask_master, flask_cohort):
    """The flask cohort recomputes both growth rates; they must equal the values stored in the master."""
    cohort = flask_cohort[0].set_index("sample_id")
    master = flask_master.set_index("sample_id").loc[cohort.index]
    for column in ("growth_rate_cell_count_h_inv", "growth_rate_OD600_h_inv"):
        np.testing.assert_allclose(cohort[column], master[column], rtol=0, atol=1e-9)


# --------------------------------------------------------------------------- known data problems
@pytest.mark.xfail(strict=True, reason="R1_Bioreactor4_33h has online_OTR = -100 (logger sentinel) and is in the "
                                       "reactor cohort; its trend_1h_OTR_slope (-24.7) enters the model")
def test_modelled_reactor_rows_have_no_sentinel_process_values(reactor_cohort):
    reactor = reactor_cohort[0]
    online = [c for c in ("online_OTR", "online_CTR") if c in reactor]
    assert online
    bad = reactor.loc[(reactor[online] < 0).any(axis=1), ["sample_id", *online]]
    assert bad.empty, bad.to_string()


@pytest.mark.xfail(strict=True, reason="Median_MFI_equivalent_Mbp equals distribution_Median_DNA_Mbp (r = 1.0) and "
                                       "Mean_MFI_equivalent_Mbp ~ distribution_Mean_DNA_Mbp (r = 0.9997); with one "
                                       "length scale for all features this counts mean and median DNA twice")
@pytest.mark.parametrize("domain", ["flask", "reactor"])
def test_no_two_model_features_are_near_identical(cohorts, domain):
    data, features = cohorts[domain]
    corr = np.corrcoef(data[features].to_numpy(float).T)
    pairs = [(features[i], features[j]) for i, j in zip(*np.triu_indices(len(features), 1)) if abs(corr[i, j]) > 0.999]
    assert not pairs, pairs


def test_identical_fcs_files_are_documented():
    """Identical FCS files in several folders (shared run-out standards, files reused by two panels) must be listed
    in docs/data/fcs_shared_files.csv, so a reader knows that two calibrations are one measurement."""
    by_hash = defaultdict(list)
    for path in sorted((RELEASE_ROOT / "fcs").rglob("*.fcs")):
        by_hash[hashlib.sha256(path.read_bytes()).hexdigest()].append(path.relative_to(RELEASE_ROOT / "fcs"))
    found = defaultdict(int)
    for paths in by_hash.values():
        if len(paths) > 1:
            found[tuple(sorted({p.parent.as_posix() for p in paths}))] += 1
    documented = pd.read_csv(CODE_ROOT / "docs" / "data" / "fcs_shared_files.csv")
    listed = {tuple(sorted((a, b))): n for a, b, n in documented[["folder_a", "folder_b", "n_identical_files"]]
              .itertuples(index=False)}
    assert dict(found) == listed


@pytest.mark.xfail(strict=False, reason="the local raw_data_FCM_paper copy (2026-12-01) predates "
                                        "qpcr/qpcr_replicate_summary.csv, which Figures 5, 6 and S6 read")
def test_release_has_the_qpcr_replicate_summary():
    assert (RELEASE_ROOT / "qpcr" / "qpcr_replicate_summary.csv").exists()
