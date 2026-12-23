"""Shared fixtures of the data, leakage and model-behaviour tests.

Markers (registered in pyproject.toml):
  data   needs the released dataset (raw_data_FCM_paper); skipped when it is missing.
  epicl  needs the `epicl` package (environment of requirements-epicl.txt); skipped elsewhere.
  slow   runs the real ML scripts (minutes); skipped unless pytest is called with --runslow.

The model helpers return the same columns for the GPR and EpICL, so one test can check both models.
"""
from __future__ import annotations

import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.release_data import CONFIG as CONFIG_DIR, RELEASE_ROOT, load_flask, load_reactor
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort, load_reactor_v04_cohort_from_release
from tests.helpers import TARGET, epicl_fit_predict, gpr_fit_predict, grouped_predictions

CODE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED = Path(__file__).resolve().parent / "expected"
HAS_EPICL = importlib.util.find_spec("epicl") is not None
HAS_RELEASE = (RELEASE_ROOT / "flask" / "flask_master.xlsx").exists()


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run the slow script traces")


def pytest_collection_modifyitems(config, items):
    skip_slow = pytest.mark.skip(reason="slow: run with --runslow")
    skip_data = pytest.mark.skip(reason=f"released dataset not found at {RELEASE_ROOT} (set FCM_RELEASE_DIR)")
    skip_epicl = pytest.mark.skip(reason="epicl not installed (use the environment of requirements-epicl.txt)")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)
        if "data" in item.keywords and not HAS_RELEASE:
            item.add_marker(skip_data)
        if "epicl" in item.keywords and not HAS_EPICL:
            item.add_marker(skip_epicl)


# --------------------------------------------------------------------------- configuration and data
@pytest.fixture(scope="session")
def gpr_config() -> dict:
    return json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def epicl_settings() -> dict:
    return json.loads((CONFIG_DIR / "epicl.json").read_text(encoding="utf-8"))["epicl"]


@pytest.fixture(scope="session")
def flask_master() -> pd.DataFrame:
    return load_flask()


@pytest.fixture(scope="session")
def reactor_master() -> pd.DataFrame:
    return load_reactor()


@pytest.fixture(scope="session")
def flask_cohort(flask_master, gpr_config):
    """(cohort, eligibility audit, features) of the 210-sample flask model, as ML/01."""
    return load_flask_v04_1_cohort(flask_master, gpr_config)


@pytest.fixture(scope="session")
def reactor_cohort(reactor_master, gpr_config):
    """(cohort, eligibility audit, features) of the 122-sample reactor model, as ML/03 (26 features)."""
    return load_reactor_v04_cohort_from_release(reactor_master, gpr_config)


@pytest.fixture(scope="session")
def cohorts(flask_cohort, reactor_cohort) -> dict:
    """domain -> (cohort, features)."""
    return {"flask": (flask_cohort[0], flask_cohort[2]), "reactor": (reactor_cohort[0], reactor_cohort[2])}


# --------------------------------------------------------------------------- models
@pytest.fixture(scope="session")
def fit_predict(gpr_config, epicl_settings):
    """fit_predict(model_name, train, test, features, fast=False) -> dict of per-row arrays.

    fast=True uses the GPR without optimiser restarts (same kernel, same leakage behaviour, ~10x faster)."""
    fast_settings = {**gpr_config["model"], "optimizer_restarts": 0}

    def run(model_name, train, test, features, fast=False, target=TARGET):
        if model_name == "gpr":
            return gpr_fit_predict(train, test, features, fast_settings if fast else gpr_config["model"], target)
        if model_name == "epicl":
            return epicl_fit_predict(train, test, features, epicl_settings, target)
        raise ValueError(model_name)

    return run


@pytest.fixture(scope="session")
def loco_cache(fit_predict, cohorts):
    """Full-settings grouped predictions per (model, domain), computed once per session."""

    @lru_cache(maxsize=None)
    def get(model_name, domain):
        data, features = cohorts[domain]
        return grouped_predictions(fit_predict, model_name, data, features)

    return get
