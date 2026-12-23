"""The shared metrics (flowpcn.metrics) and the GPR uncertainty split (flowpcn.gpr).

The metric functions replace copies that lived in ML/01, ML/02, ML/18, flowpcn.gpr, epicl_transfer and the Table S2 /
S7 figure helpers. The legacy formulas below are verbatim copies of those originals: the shared versions must give the
same numbers, so the refactor cannot change a published value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flowpcn import metrics
from flowpcn.gpr import build_gpr, fit_gpr, gpr_uncertainty_split, predict_gpr


@pytest.fixture
def frame():
    rng = np.random.default_rng(7)
    y = rng.gamma(2.0, 60.0, 200)
    p = y + rng.normal(0, 25, 200)
    sd = np.abs(rng.normal(30, 8, 200))
    return pd.DataFrame({"observed": y, "predicted": p, "prediction_std": sd, "lower_95": p - 1.96 * sd,
                         "upper_95": p + 1.96 * sd, "time_window": np.where(np.arange(200) < 100, "before 6 h",
                                                                             "from 6 h"), "group_id": "g"})


def test_point_metrics_match_hand_computed_values():
    y, p = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 1.5, 3.5, 3.5])
    assert metrics.rmse(y, p) == pytest.approx(0.5)
    assert metrics.mae(y, p) == pytest.approx(0.5)
    assert metrics.bias(y, p) == pytest.approx(0.0)
    assert metrics.r2(y, p) == pytest.approx(1 - 1.0 / 5.0)
    assert metrics.pearson_r(y, p) == pytest.approx(np.corrcoef(y, p)[0, 1])
    assert np.isnan(metrics.pearson_r(y, np.ones(4))) and np.isnan(metrics.r2(np.ones(4), p))


def test_interval_helpers():
    lower, upper = metrics.gaussian_interval(np.array([10.0]), np.array([2.0]), z=metrics.Z95_ROUNDED)
    assert lower[0] == pytest.approx(10 - 3.92) and upper[0] == pytest.approx(10 + 3.92)
    assert metrics.Z95 == pytest.approx(stats.norm.ppf(0.975))
    assert metrics.interval_coverage([1, 5, 9], [0, 0, 0], [2, 6, 8]) == pytest.approx(2 / 3)


def test_metrics_by_time_window_equals_the_ml01_ml02_copies(frame):
    def window_metrics(table, label):  # verbatim from ML/01 and ML/02
        rows = []
        for window, part in [("all", table)] + list(table.groupby("time_window")):
            error = part["predicted"] - part["observed"]
            rows.append({"model": label, "window": window, "n": len(part),
                         "pearson_r": float(np.corrcoef(part["observed"], part["predicted"])[0, 1]),
                         "mae": float(error.abs().mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                         "bias": float(error.mean())})
        return rows

    old, new = pd.DataFrame(window_metrics(frame, "x")), pd.DataFrame(metrics.metrics_by_time_window(frame, "x"))
    pd.testing.assert_frame_equal(old, new, check_exact=False, rtol=1e-12)


def test_prediction_statistics_equals_its_former_implementation(frame):
    from flowpcn.gpr import prediction_statistics

    y, p, s = frame.observed.to_numpy(), frame.predicted.to_numpy(), frame.prediction_std.to_numpy()
    residual = p - y
    old = {"n": len(frame), "pearson_r": float(stats.pearsonr(y, p).statistic),
           "r2": float(1 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2)),
           "rmse": float(np.sqrt(np.mean(residual ** 2))), "mae": float(np.mean(np.abs(residual))),
           "bias": float(np.mean(residual)),
           "nominal_95_interval_coverage": float(np.mean((y >= p - 1.96 * s) & (y <= p + 1.96 * s)))}
    new = prediction_statistics(frame)
    assert list(new) == list(old)
    for key in old:
        assert new[key] == pytest.approx(old[key], rel=1e-12), key


def test_prediction_summary_equals_its_former_implementation(frame):
    from sklearn.metrics import r2_score

    from flowpcn.gpr import prediction_summary

    y, p, sd = frame.observed.to_numpy(float), frame.predicted.to_numpy(float), frame.prediction_std.to_numpy(float)
    residual = p - y
    old = dict(n=len(y), n_cultivations=1, pearson_r=float(np.corrcoef(y, p)[0, 1]), r2=float(r2_score(y, p)),
               rmse=float(np.sqrt(np.mean(residual ** 2))), mae=float(np.mean(abs(residual))),
               bias=float(np.mean(residual)), n_negative_predictions=int((p < 0).sum()),
               nominal_95_coverage=float(np.mean(abs(residual) <= 1.96 * sd)),
               mean_interval_width=float(np.mean(2 * 1.96 * sd)))
    new = prediction_summary(frame)
    assert list(new) == list(old)
    for key in old:
        assert new[key] == pytest.approx(old[key], rel=1e-12), key


def test_gpr_uncertainty_split_adds_up_to_the_predictive_variance():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60)})
    y = 50 + 20 * X["a"] + rng.normal(0, 5, 60)
    model = build_gpr({"optimizer_restarts": 0})
    fit_gpr(model, X, y)
    far = pd.DataFrame({"a": [0.0, 8.0], "b": [0.0, 8.0]})
    mean, std = predict_gpr(model, far)
    epistemic, aleatoric = gpr_uncertainty_split(model, std)
    np.testing.assert_allclose(epistemic ** 2 + aleatoric ** 2, std ** 2, rtol=1e-9)
    assert aleatoric == pytest.approx(np.sqrt(model.named_steps["gpr"].kernel_.k2.noise_level) * y.std(ddof=0),
                                      rel=1e-9)
    assert epistemic[1] > epistemic[0]  # far from the data the function is unknown
