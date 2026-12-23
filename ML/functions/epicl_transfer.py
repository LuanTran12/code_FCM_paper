"""EpICL (Braun, Jordan, Bach, Holzmueller 2026, arXiv:2612.04473; package `epicl`) for ML/09 and ML/10.

EpICL is a tabular in-context regressor (frozen Kumo-Tabular trunk + retrained head) whose output is a Student-t
process: besides the predictive law of a new label it gives the posterior of the function, so each row's predictive
SD splits into an epistemic part sigma_e (lack of data, shrinks with more context) and an aleatoric part sigma_a
(noise), and the labels of the rows of one held-out run get a JOINT law. No training and no tuning: fit stores the
rows, one forward pass conditions on them. Weights: Hugging Face PotoSacho/epicl at the pinned revision v1.0.0.
Needs Python >= 3.11 (env fcm_epicl) and runs on CPU only (float64; Apple MPS has no float64).

fit_predict returns a dict of per-row arrays plus the joint log-density of the whole test block (one held-out run).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

from flowpcn import metrics

Z95 = metrics.Z95


def make_regressor(settings: dict):
    from epicl import EpICLRegressor

    return EpICLRegressor(size=settings["size"], latent=settings.get("latent", False), device="cpu",
                          random_state=settings["seed"])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features, target, settings, joint=True) -> dict:
    """Fit on ``train`` (context) and return the predictive summary of every ``test`` row."""
    start = time.time()
    X_train, X_test = train[features].to_numpy(float), test[features].to_numpy(float)
    y_test = test[target].to_numpy(float)
    model = make_regressor(settings).fit(X_train, train[target].to_numpy(float))
    coverage = settings["coverage"]
    lo, hi = model.predict_interval(X_test, coverage=coverage)
    mean_lo, mean_hi = model.predict_mean_interval(X_test, coverage=coverage)
    out = {
        "predicted": model.predict(X_test), "prediction_std": model.predict_std(X_test),
        "lower_95": lo, "upper_95": hi, "mean_lower_95": mean_lo, "mean_upper_95": mean_hi,
        "sigma_epistemic": model.predict_epistemic(X_test), "sigma_aleatoric": model.predict_aleatoric(X_test),
        "logpdf": model.predict_logpdf(X_test, y_test), "pit": model.predict_cdf(X_test, y_test),
    }
    out["joint_logpdf"] = float(model.joint_logpdf(X_test, y_test)) if joint else np.nan
    out["seconds"] = time.time() - start
    out["n_context"] = len(train)
    return out


def pooled(source: pd.DataFrame, train: pd.DataFrame, features, target) -> tuple[pd.DataFrame, list]:
    """Flask + reactor training rows in one context with an is_reactor indicator (as the GPR/TabPFN pooled methods)."""
    cols = [*features, target]
    data = pd.concat([source[cols].assign(is_reactor=0.0), train[cols].assign(is_reactor=1.0)], ignore_index=True)
    return data, [*features, "is_reactor"]


def statistics(part: pd.DataFrame) -> dict:
    """Uncertainty-aware scores of one prediction block (EpICL columns; GPR rows need only mean/std, see gaussian_nll)."""
    y = part["observed"].to_numpy(float)
    s = {"coverage_95": metrics.interval_coverage(y, part["lower_95"], part["upper_95"]),
         "mean_interval_width": metrics.mean_interval_width(part["lower_95"], part["upper_95"])}
    if "logpdf" in part:
        s["nll"] = float(-part["logpdf"].mean())
        s["epistemic_share"] = float(np.mean(part["sigma_epistemic"] ** 2 / part["prediction_std"] ** 2))
        s["sigma_epistemic_mean"] = float(part["sigma_epistemic"].mean())
        s["sigma_aleatoric_mean"] = float(part["sigma_aleatoric"].mean())
        s["pit_ks"] = float(stats.kstest(part["pit"], "uniform").statistic)  # 0 = perfectly calibrated
    else:
        s["nll"] = gaussian_nll(part)
    return s


def gaussian_nll(part: pd.DataFrame) -> float:
    """Mean marginal negative log-likelihood of a Gaussian predictive law (GPR)."""
    return float(-stats.norm.logpdf(part["observed"], part["predicted"], part["prediction_std"]).mean())


QUANTILE_GRID = (np.arange(199) + 0.5) / 199  # 0.25 % ... 99.75 %; index 99 is the median


def fit_predict_log(train: pd.DataFrame, test: pd.DataFrame, features, target, settings) -> dict:
    """EpICL fitted on ln(target); every output returned on the target (PCN) scale.

    median = exp(median of ln y) (exact: exp is monotone); mean_approx = mean of exp over the quantile grid, i.e. the
    mean of the central 99.5 % of the law (exp of a Student-t tail has no finite mean, so the full mean is undefined);
    interval = exp(log-scale interval), positive by construction; logpdf on the PCN scale = log density of ln y - ln y.
    """
    start = time.time()
    X_train, X_test = train[features].to_numpy(float), test[features].to_numpy(float)
    y_test = test[target].to_numpy(float)
    model = make_regressor(settings).fit(X_train, np.log(train[target].to_numpy(float)))
    q = model.predict_quantiles(X_test, alphas=QUANTILE_GRID)
    lo, hi = model.predict_interval(X_test, coverage=settings["coverage"])
    mean_lo, mean_hi = model.predict_mean_interval(X_test, coverage=settings["coverage"])  # epistemic only
    logpdf = model.predict_logpdf(X_test, np.log(y_test)) - np.log(y_test)
    return {"median": np.exp(q[:, 99]), "mean_approx": np.exp(q).mean(axis=1), "lower_95": np.exp(lo),
            "upper_95": np.exp(hi), "mean_lower_95": np.exp(mean_lo), "mean_upper_95": np.exp(mean_hi),
            "logpdf": logpdf, "sigma_epistemic_log": model.predict_epistemic(X_test),
            "prediction_std_log": model.predict_std(X_test), "seconds": time.time() - start}
