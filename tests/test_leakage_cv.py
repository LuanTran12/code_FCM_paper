"""Train/test leakage checks on the real cohorts, for the library code paths of the paper models.

Leakage = information of a held-out sample reaching the model that predicts it. The checks:
  spy        every fit is recorded; no predicted sample (or its cultivation/run) may be among the training rows
  fitted     imputer, scaler and target normalisation are fitted on the training rows only
  canary     overwriting the held-out labels must not change a single prediction
  isolation  a test row is predicted the same alone or together with other test rows
  control    a deliberately leaky model must fail the canary (proves the canary can fail)
  scramble   with targets shuffled across samples the models must learn nothing (R2 ~ 0)
The scripts themselves are traced in test_script_trace.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import flowpcn.gpr as gpr_module
from flowpcn.gpr import build_gpr, fit_gpr, grouped_gpr_predictions, predict_gpr
from ML.functions import reactor_evaluation, strain_transfer
from tests.helpers import DOMAINS, MODELS, TARGET, grouped_predictions, r2

pytestmark = pytest.mark.data
# The unchanged GPR is not bit-reproducible: multithreaded linear algebra sums in a varying order and the kernel
# optimiser amplifies it to ~1e-8 relative between runs. A leak of the (x10, shuffled) labels changes predictions by
# far more (see the positive control), so "unchanged" means within this tolerance.
NOISE_RTOL = 1e-6


@pytest.fixture(scope="module")
def fast_settings(gpr_config):
    return {**gpr_config["model"], "optimizer_restarts": 0}


def probe_groups(data):
    groups = sorted(data["group_id"].unique())
    return [groups[0], groups[len(groups) // 2]]


class FitSpy:
    """Records the training rows (DataFrame index) of every GPR fit and the rows each fitted model predicts."""

    def __init__(self, data):
        self.groups = data["group_id"]
        self.training = {}
        self.pairs = []

    def install(self, monkeypatch, *modules):
        original_fit, original_predict = gpr_module.fit_gpr, gpr_module.predict_gpr

        def fit(model, X, y):
            self.training[id(model)] = set(X.index)
            return original_fit(model, X, y)

        def predict(model, X):
            self.pairs.append((self.training[id(model)], set(X.index)))
            return original_predict(model, X)

        for module in modules:
            monkeypatch.setattr(module, "fit_gpr", fit)
            monkeypatch.setattr(module, "predict_gpr", predict)

    def assert_no_leak(self):
        assert self.pairs, "no fit was recorded"
        for train_rows, test_rows in self.pairs:
            assert not train_rows & test_rows, "a predicted sample was a training sample"
            shared = set(self.groups.loc[list(train_rows)]) & set(self.groups.loc[list(test_rows)])
            assert not shared, f"held-out group(s) {shared} in the training rows"


# --------------------------------------------------------------------------- spy
@pytest.mark.parametrize("domain", DOMAINS)
def test_grouped_gpr_never_trains_on_the_held_out_group(monkeypatch, cohorts, fast_settings, domain):
    data, features = cohorts[domain]
    spy = FitSpy(data)
    spy.install(monkeypatch, gpr_module)
    predictions, audit = grouped_gpr_predictions(data, features, target=TARGET, group_column="group_id",
                                                 model_settings=fast_settings, metadata_columns=("sample_id",))
    spy.assert_no_leak()
    assert len(spy.pairs) == data["group_id"].nunique()
    assert predictions["sample_id"].is_unique and len(predictions) == len(data)


def test_reactor_scenarios_and_permutation_never_train_on_the_held_out_run(monkeypatch, cohorts, gpr_config,
                                                                           fast_settings):
    data, features = cohorts["reactor"]
    spy = FitSpy(data)
    spy.install(monkeypatch, reactor_evaluation)
    scenarios = {"DNA only": gpr_config["dna"], "Full reactor": features}
    reactor_evaluation.refit_reactor_scenarios(data, scenarios, target=TARGET, group_column="group_id",
                                               model_settings=fast_settings)
    families = {"DRAQ5": gpr_config["dna"], "scatter": gpr_config["scatter"]}
    reactor_evaluation.grouped_reactor_permutation(data, features, families, target=TARGET, group_column="group_id",
                                                   model_settings=fast_settings, repeats=1)
    spy.assert_no_leak()


def test_strain_transfer_holds_out_every_cultivation_of_the_construct(monkeypatch, cohorts, fast_settings):
    data, features = cohorts["flask"]
    spy = FitSpy(data)
    spy.install(monkeypatch, strain_transfer)
    for direction, held_out in (("Forward", "18460bp"), ("Reverse", "18460bp_DH5a")):
        test, train = data.loc[data["construct_id"].eq(held_out)], data.loc[~data["construct_id"].eq(held_out)]
        strain_transfer.fit_transfer_scenario(train, test, features, target=TARGET, model_settings=fast_settings,
                                              scenario=direction)
        assert held_out not in set(data.loc[list(spy.pairs[-1][0]), "construct_id"])
    spy.assert_no_leak()


# --------------------------------------------------------------------------- what is fitted on which rows
@pytest.mark.parametrize("domain", DOMAINS)
def test_preprocessing_and_target_scaling_are_fitted_on_training_rows_only(cohorts, fast_settings, domain):
    data, features = cohorts[domain]
    held_out = probe_groups(data)[1]
    train = data.loc[data["group_id"].ne(held_out)]
    model = build_gpr(fast_settings)
    fit_gpr(model, train[features], train[TARGET])
    imputer, scaler, gpr = (model.named_steps[k] for k in ("imputer", "scaler", "gpr"))
    X = train[features].to_numpy(float)
    np.testing.assert_allclose(imputer.statistics_, np.median(X, axis=0), rtol=0, atol=0)
    np.testing.assert_allclose(scaler.mean_, X.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(scaler.scale_, X.std(axis=0), rtol=1e-12)
    np.testing.assert_allclose(gpr._y_train_mean, train[TARGET].mean(), rtol=1e-12)
    all_rows = data[features].to_numpy(float)
    assert not np.allclose(scaler.mean_, all_rows.mean(axis=0), rtol=1e-6), "scaler looks fitted on all rows"


# --------------------------------------------------------------------------- label canary and its positive control
def scrambled_labels(data, group, factor=10.0):
    """Copy of ``data`` with the labels of ``group`` shuffled, multiplied by ``factor`` and shifted."""
    changed = data.copy()
    mask = changed["group_id"].eq(group)
    values = changed.loc[mask, TARGET].to_numpy(float)
    changed.loc[mask, TARGET] = np.random.default_rng(1).permutation(values) * factor + 5.0
    return changed


@pytest.mark.parametrize("domain", DOMAINS)
def test_held_out_labels_do_not_change_gpr_predictions(cohorts, fast_settings, domain):
    data, features = cohorts[domain]
    for group in probe_groups(data):
        kwargs = dict(target=TARGET, group_column="group_id", model_settings=fast_settings, evaluation_groups=[group])
        original, _ = grouped_gpr_predictions(data, features, **kwargs)
        changed, _ = grouped_gpr_predictions(scrambled_labels(data, group), features, **kwargs)
        np.testing.assert_allclose(original["predicted"], changed["predicted"], rtol=NOISE_RTOL)
        np.testing.assert_allclose(original["prediction_std"], changed["prediction_std"], rtol=NOISE_RTOL)


def test_held_out_labels_do_not_change_reactor_scenario_predictions(cohorts, fast_settings):
    data, features = cohorts["reactor"]
    group = probe_groups(data)[0]
    kwargs = dict(target=TARGET, group_column="group_id", model_settings=fast_settings)
    scenarios = {"Full reactor": features}
    original = reactor_evaluation.refit_reactor_scenarios(data, scenarios, **kwargs)[0]
    changed = reactor_evaluation.refit_reactor_scenarios(scrambled_labels(data, group), scenarios, **kwargs)[0]
    fold = original["held_out_group"].eq(group)
    np.testing.assert_allclose(original.loc[fold, "predicted"], changed.loc[fold, "predicted"], rtol=NOISE_RTOL)


@pytest.mark.epicl
@pytest.mark.parametrize("domain", DOMAINS)
def test_held_out_labels_do_not_change_epicl_predictions(cohorts, fit_predict, domain):
    data, features = cohorts[domain]
    group = probe_groups(data)[1]
    changed = scrambled_labels(data, group)
    train, test = data.loc[data["group_id"].ne(group)], data.loc[data["group_id"].eq(group)]
    original = fit_predict("epicl", train, test, features)
    perturbed = fit_predict("epicl", train, changed.loc[changed["group_id"].eq(group)], features)
    for key in ("predicted", "prediction_std", "lower_95", "upper_95", "sigma_epistemic", "sigma_aleatoric"):
        np.testing.assert_allclose(original[key], perturbed[key], rtol=1e-9, err_msg=key)


@pytest.mark.parametrize("model_name", MODELS)
def test_canary_detects_a_deliberately_leaky_model(cohorts, fit_predict, model_name):
    """Positive control: a model that also trains on the held-out rows must react to their labels."""
    data, features = cohorts["reactor"]
    group = probe_groups(data)[1]

    def leaky(table):
        test = table.loc[table["group_id"].eq(group)]
        return fit_predict(model_name, table, test, features, fast=True)["predicted"]  # trains on all rows

    original, changed = leaky(data), leaky(scrambled_labels(data, group))
    assert not np.allclose(original, changed, rtol=1e-3), "the canary would miss a leak"


# --------------------------------------------------------------------------- test rows are independent
@pytest.mark.parametrize("domain", DOMAINS)
def test_gpr_prediction_of_a_row_does_not_depend_on_other_test_rows(cohorts, fast_settings, domain):
    data, features = cohorts[domain]
    group = probe_groups(data)[1]
    train, test = data.loc[data["group_id"].ne(group)], data.loc[data["group_id"].eq(group)]
    model = build_gpr(fast_settings)
    fit_gpr(model, train[features], train[TARGET])
    batch_mean, batch_std = predict_gpr(model, test[features])
    single = [predict_gpr(model, test[features].iloc[[i]]) for i in range(len(test))]
    np.testing.assert_allclose(batch_mean, [m[0] for m, _ in single], rtol=1e-10)
    np.testing.assert_allclose(batch_std, [s[0] for _, s in single], rtol=1e-10)


@pytest.mark.epicl
def test_epicl_prediction_of_a_row_does_not_depend_on_other_test_rows(cohorts, fit_predict):
    """EpICL adds a numerical jitter that scales with the test batch (features only, no labels): allow 1e-4."""
    data, features = cohorts["reactor"]
    group = probe_groups(data)[1]
    train, test = data.loc[data["group_id"].ne(group)], data.loc[data["group_id"].eq(group)]
    batch = fit_predict("epicl", train, test, features)
    for i in (0, len(test) // 2, len(test) - 1):
        alone = fit_predict("epicl", train, test.iloc[[i]], features)
        np.testing.assert_allclose(alone["predicted"], batch["predicted"][i], rtol=1e-4)
        np.testing.assert_allclose(alone["prediction_std"], batch["prediction_std"][i], rtol=1e-4)


# --------------------------------------------------------------------------- y-scrambling
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_models_learn_nothing_from_scrambled_targets(cohorts, fit_predict, loco_cache, model_name, domain):
    """Shuffling the targets across samples breaks every real feature-target link. If the grouped validation still
    found skill, structure (e.g. group identity) would be leaking into the predictions."""
    data, features = cohorts[domain]
    real = loco_cache(model_name, domain)
    assert r2(real["observed"], real["predicted"]) > 0.6
    seeds = (0, 1, 2) if model_name == "gpr" else (0,)
    for seed in seeds:
        shuffled = data.copy()
        shuffled[TARGET] = np.random.default_rng(seed).permutation(shuffled[TARGET].to_numpy(float))
        predictions = grouped_predictions(fit_predict, model_name, shuffled, features, fast=True)
        assert r2(predictions["observed"], predictions["predicted"]) < 0.1, f"seed {seed}"
