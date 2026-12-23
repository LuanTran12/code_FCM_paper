"""Expected behaviour of the paper models (GPR and EpICL) on the real cohorts.

  reproduction  grouped validation gives the published metrics (tests/expected/paper_metrics.json)
  determinism   refitting gives the same predictions
  skill         the models beat "predict the training mean"
  invariance    training-row order, feature order and feature units do not matter
  physics       more DNA per cell -> higher PCN; a larger plasmid at the same DNA signal -> lower PCN
  uncertainty   95 % intervals cover about 95 %, uncertainty grows outside the data and shrinks with more data
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.helpers import DOMAINS, MODELS, TARGET, grouped_predictions, rmse

pytestmark = pytest.mark.data

EXPECTED_FILE = Path(__file__).resolve().parent / "expected" / "paper_metrics.json"
TOLERANCE = {"gpr": 1e-6, "epicl": 1e-4}
DNA_AMOUNT = ["Mean_MFI_equivalent_Mbp", "Median_MFI_equivalent_Mbp", "distribution_Median_DNA_Mbp",
              "distribution_Mean_DNA_Mbp", "distribution_IQR_DNA_Mbp", "distribution_P10_DNA_Mbp",
              "distribution_P90_DNA_Mbp"]  # features in Mbp per cell; CV, skewness, kurtosis and fractions are unitless


def summary(frame) -> dict:
    y, p = frame["observed"].to_numpy(float), frame["predicted"].to_numpy(float)
    return {"n": len(frame), "pearson_r": float(np.corrcoef(y, p)[0, 1]), "rmse": rmse(y, p),
            "mae": float(np.mean(np.abs(p - y))), "bias": float(np.mean(p - y))}


def one_fold(cohorts, domain):
    data, features = cohorts[domain]
    group = sorted(data["group_id"].unique())[len(data["group_id"].unique()) // 2]
    return data.loc[data["group_id"].ne(group)], data.loc[data["group_id"].eq(group)], features


# --------------------------------------------------------------------------- reproduction and sanity
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_grouped_validation_reproduces_the_paper_metrics(loco_cache, model_name, domain):
    expected = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))[model_name]
    predictions = loco_cache(model_name, domain)
    scopes = {f"{domain}_all": predictions}
    if domain == "reactor":  # Figure 6: Bioreactor 4, 2 to 14 h
        scopes["reactor_figure6"] = predictions.loc[predictions["group_id"].str.endswith("Bioreactor4")
                                                    & predictions["time_h"].between(2, 14)]
    for scope, frame in scopes.items():
        got, want = summary(frame), expected[scope]
        assert got["n"] == want["n"], scope
        for key in ("pearson_r", "rmse", "mae", "bias"):
            assert got[key] == pytest.approx(want[key], rel=TOLERANCE[model_name], abs=1e-9), f"{scope} {key}"


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_every_sample_gets_one_finite_out_of_group_prediction(loco_cache, cohorts, model_name, domain):
    predictions = loco_cache(model_name, domain)
    data = cohorts[domain][0]
    assert predictions["sample_id"].is_unique and set(predictions["sample_id"]) == set(data["sample_id"])
    assert (predictions["group_id"] == predictions["held_out_group"]).all()
    assert np.isfinite(predictions[["predicted", "prediction_std", "lower_95", "upper_95"]].to_numpy()).all()
    assert (predictions["prediction_std"] > 0).all()


@pytest.mark.parametrize("model_name", MODELS)
def test_refitting_gives_identical_predictions(cohorts, fit_predict, model_name):
    train, test, features = one_fold(cohorts, "reactor")
    first = fit_predict(model_name, train, test, features)
    second = fit_predict(model_name, train, test, features)
    for key in ("predicted", "prediction_std"):
        # GPR: multithreaded BLAS makes refits differ by up to ~1e-8 relative (see test_leakage_cv.NOISE_RTOL)
        np.testing.assert_allclose(first[key], second[key], rtol=1e-6 if model_name == "gpr" else 1e-9)


# --------------------------------------------------------------------------- skill
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_models_beat_predicting_the_training_mean(loco_cache, cohorts, model_name, domain):
    data = cohorts[domain][0]
    predictions = loco_cache(model_name, domain)
    means = {g: data.loc[data["group_id"].ne(g), TARGET].mean() for g in data["group_id"].unique()}
    baseline = rmse(predictions["observed"], predictions["group_id"].map(means))
    assert rmse(predictions["observed"], predictions["predicted"]) < 0.7 * baseline


# --------------------------------------------------------------------------- invariances
INVARIANCE_TOLERANCE = {"gpr": 1e-6, "epicl": 1e-3}


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_training_row_order_does_not_matter(cohorts, fit_predict, model_name, domain):
    train, test, features = one_fold(cohorts, domain)
    reference = fit_predict(model_name, train, test, features)
    shuffled = fit_predict(model_name, train.sample(frac=1, random_state=3), test, features)
    np.testing.assert_allclose(shuffled["predicted"], reference["predicted"], rtol=INVARIANCE_TOLERANCE[model_name])


EPICL_ORDER = ("EpICL draws its 8 preprocessing views from the column order: reversing the columns changes the "
               "predictions by up to 8 PCN (5-9 %), as much as changing its seed (test_epicl_seed_noise...)")


@pytest.mark.parametrize("model_name, domain", [
    ("gpr", "flask"), ("gpr", "reactor"),
    *[pytest.param("epicl", d, marks=[pytest.mark.epicl, pytest.mark.xfail(strict=True, reason=EPICL_ORDER)])
      for d in DOMAINS],
])
def test_feature_order_does_not_matter(cohorts, fit_predict, model_name, domain):
    train, test, features = one_fold(cohorts, domain)
    reference = fit_predict(model_name, train, test, features)
    reordered = fit_predict(model_name, train, test, features[::-1])
    np.testing.assert_allclose(reordered["predicted"], reference["predicted"], rtol=INVARIANCE_TOLERANCE[model_name])


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_feature_units_do_not_matter(cohorts, fit_predict, model_name, domain):
    """Mbp -> kbp for the DNA amount features: standardisation must make the model unit-free."""
    train, test, features = one_fold(cohorts, domain)
    reference = fit_predict(model_name, train, test, features)
    to_kbp = lambda frame: frame.assign(**{c: frame[c] * 1000.0 for c in DNA_AMOUNT})  # noqa: E731
    rescaled = fit_predict(model_name, to_kbp(train), to_kbp(test), features)
    np.testing.assert_allclose(rescaled["predicted"], reference["predicted"], rtol=INVARIANCE_TOLERANCE[model_name])


# --------------------------------------------------------------------------- physics
def perturbed_holdout_change(cohorts, fit_predict, model_name, domain, perturb):
    """Predicted PCN change of every held-out sample when its features are perturbed (models trained as usual)."""
    data, features = cohorts[domain]
    changes = []
    for group in sorted(data["group_id"].unique()):
        train, test = data.loc[data["group_id"].ne(group)], data.loc[data["group_id"].eq(group)]
        both = pd.concat([test, perturb(test.copy())], ignore_index=True)
        predicted = fit_predict(model_name, train, both, features, fast=True)["predicted"]
        changes.append(predicted[len(test):] - predicted[:len(test)])
    return np.concatenate(changes)


DNA_LOCATION = [c for c in DNA_AMOUNT if c != "distribution_IQR_DNA_Mbp"]
FLASK_GPR_NOT_MONOTONE = ("flask GPR: +0.5 Mbp per cell lowers 87 % of the predictions (mean -8.6 PCN; reactor GPR: "
                          "+8.6 PCN, 98 % up). Within replicates of a construct and time, more DNA does mean more PCN "
                          "(r = 0.66), so the flask model does not follow the physical direction locally.")
FLASK_EPICL_NOT_MONOTONE = "flask EpICL: +0.5 Mbp per cell lowers the mean prediction (-4.3 PCN; 37 % up), as the GPR"
EPICL_SIZE = "EpICL: +20 % plasmid size at the same DNA signal raises the mean prediction (+2.4 PCN; 31 % down)"


@pytest.mark.parametrize("model_name, domain", [
    pytest.param("gpr", "flask", marks=pytest.mark.xfail(strict=True, reason=FLASK_GPR_NOT_MONOTONE)),
    ("gpr", "reactor"),
    pytest.param("epicl", "flask", marks=[pytest.mark.epicl, pytest.mark.xfail(strict=True, reason=FLASK_EPICL_NOT_MONOTONE)]),
    pytest.param("epicl", "reactor", marks=pytest.mark.epicl),
])
def test_more_dna_per_cell_predicts_a_higher_pcn(cohorts, fit_predict, model_name, domain):
    """Extra plasmid DNA adds the same amount to every cell: shift the DNA location features by +0.5 Mbp
    (about 4 % of the median cell) and keep the shape features. The predicted PCN should rise for most samples."""
    change = perturbed_holdout_change(cohorts, fit_predict, model_name, domain,
                                      lambda t: t.assign(**{c: t[c] + 0.5 for c in DNA_LOCATION}))
    assert change.mean() > 0 and (change > 0).mean() > 0.6, (change.mean(), (change > 0).mean())


@pytest.mark.parametrize("model_name", [
    "gpr", pytest.param("epicl", marks=[pytest.mark.epicl, pytest.mark.xfail(strict=True, reason=EPICL_SIZE)])])
def test_larger_plasmid_at_the_same_dna_signal_predicts_a_lower_pcn(cohorts, fit_predict, model_name):
    """PCN = plasmid DNA / plasmid size, so +20 % plasmid size at an unchanged DNA signal should lower the PCN."""
    change = perturbed_holdout_change(cohorts, fit_predict, model_name, "flask",
                                      lambda t: t.assign(plasmid_size_kbp=t["plasmid_size_kbp"] * 1.20))
    assert change.mean() < 0 and (change < 0).mean() > 0.6, (change.mean(), (change < 0).mean())


# --------------------------------------------------------------------------- uncertainty
@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_95_percent_intervals_cover_about_95_percent(loco_cache, model_name, domain):
    p = loco_cache(model_name, domain)
    coverage = float(((p["observed"] >= p["lower_95"]) & (p["observed"] <= p["upper_95"])).mean())
    assert 0.85 <= coverage <= 1.0, coverage


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("model_name", MODELS)
def test_uncertainty_grows_outside_the_training_data(cohorts, fit_predict, model_name, domain):
    train, test, features = one_fold(cohorts, domain)
    sd = train[DNA_AMOUNT].std()
    far = test.assign(**{c: test[c] + 5 * sd[c] for c in DNA_AMOUNT})
    near_sd = fit_predict(model_name, train, test, features)["prediction_std"]
    far_sd = fit_predict(model_name, train, far, features)["prediction_std"]
    assert np.median(far_sd) > 1.5 * np.median(near_sd)


@pytest.mark.epicl
@pytest.mark.parametrize("domain", DOMAINS)
def test_epicl_interval_contains_the_prediction_and_the_variances_add_up(loco_cache, domain):
    p = loco_cache("epicl", domain)
    assert (p["lower_95"] <= p["predicted"]).all() and (p["predicted"] <= p["upper_95"]).all()
    np.testing.assert_allclose(p["sigma_epistemic"] ** 2 + p["sigma_aleatoric"] ** 2, p["prediction_std"] ** 2,
                               rtol=1e-9)


EPICL_NESTING = ("flask: for 8 of 210 high-PCN samples the 95 % interval of the mean (epistemic only) reaches up to "
                 "19.5 PCN outside the predictive 95 % interval (8-view mixture with a warp); reactor rows are nested")


@pytest.mark.epicl
@pytest.mark.parametrize("domain", [pytest.param("flask", marks=pytest.mark.xfail(strict=True, reason=EPICL_NESTING)),
                                    "reactor"])
def test_epicl_interval_of_the_mean_lies_inside_the_predictive_interval(loco_cache, domain):
    p = loco_cache("epicl", domain)
    assert (p["mean_lower_95"] >= p["lower_95"] - 1e-9).all() and (p["mean_upper_95"] <= p["upper_95"] + 1e-9).all()


@pytest.mark.epicl
def test_epicl_seed_noise_is_small_compared_with_its_error(cohorts, fit_predict, epicl_settings, loco_cache):
    """EpICL averages 8 randomly drawn preprocessing views; the seed picks them. Other seeds move the predictions of
    a reactor fold by up to ~6 PCN: real, but small against the leave-one-run-out RMSE (~40 PCN)."""
    from tests.helpers import epicl_fit_predict

    train, test, features = one_fold(cohorts, "reactor")
    reference = fit_predict("epicl", train, test, features)["predicted"]
    spread = max(np.max(np.abs(epicl_fit_predict(train, test, features, {**epicl_settings, "seed": seed})["predicted"]
                               - reference)) for seed in (0, 1, 7))
    loro = loco_cache("epicl", "reactor")
    assert 1.0 < spread < 0.25 * rmse(loro["observed"], loro["predicted"]), spread


@pytest.mark.epicl
def test_epicl_epistemic_uncertainty_shrinks_with_more_training_runs(cohorts, fit_predict):
    data, features = cohorts["reactor"]
    ratios = []
    for group in sorted(data["group_id"].unique()):
        others = sorted(set(data["group_id"]) - {group})
        test = data.loc[data["group_id"].eq(group)]
        one = fit_predict("epicl", data.loc[data["group_id"].eq(others[0])], test, features)
        seven = fit_predict("epicl", data.loc[data["group_id"].isin(others)], test, features)
        ratios.append(np.median(one["sigma_epistemic"]) / np.median(seven["sigma_epistemic"]))
    assert np.median(ratios) > 1.5, ratios
