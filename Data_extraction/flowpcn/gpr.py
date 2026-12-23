"""Gaussian process regression with grouped leave-one-group-out validation (Methods: Machine learning).

The model is a median imputer, a standard scaler and one Gaussian process (constant x RBF + white noise kernel,
normalised target, 10 optimiser restarts, seed 42). Every held-out cultivation (flask) or run (reactor) is predicted
by a model that never saw any sample of that group.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import metrics

DEFAULT_SETTINGS = {
    "seed": 42,
    "optimizer_restarts": 10,
    "constant_initial": 1.0,
    "constant_bounds": [0.001, 1000.0],
    "length_scale_initial": 1.0,
    "length_scale_bounds": [0.01, 100.0],
    "noise_initial": 1.0,
    "noise_bounds": [0.000001, 10.0],
    "alpha": 0.0,
    "normalize_y": True,
}
INTERVAL_Z = metrics.Z95_ROUNDED  # 95 % interval = mean +- 1.96 SD


def build_gpr(settings: dict | None = None) -> Pipeline:
    """Model definition: median imputer, standard scaler, GPR (constant x RBF + white noise)."""
    s = {**DEFAULT_SETTINGS, **(settings or {})}
    kernel = (ConstantKernel(s["constant_initial"], tuple(s["constant_bounds"]))
              * RBF(s["length_scale_initial"], tuple(s["length_scale_bounds"]))
              + WhiteKernel(s["noise_initial"], tuple(s["noise_bounds"])))
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("gpr", GaussianProcessRegressor(
            kernel=kernel, alpha=s["alpha"], normalize_y=s["normalize_y"],
            n_restarts_optimizer=s["optimizer_restarts"], random_state=s["seed"])),
    ])


def fit_gpr(model: Pipeline, X, y) -> dict:
    """Fit the model; return the fitted kernel, its log marginal likelihood and optimiser warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    gpr = model.named_steps["gpr"]
    return {
        "kernel": str(gpr.kernel_),
        "kernel_parameters": gpr.kernel_.theta.tolist(),
        "log_marginal_likelihood": float(gpr.log_marginal_likelihood_value_),
        "warnings": [str(w.message) for w in caught],
    }


def predict_gpr(model: Pipeline, X: pd.DataFrame):
    """Predictive mean and standard deviation (no clipping). X must hold finite features in the fitted order."""
    if list(X.columns) != list(model.feature_names_in_) or not np.isfinite(X.to_numpy(float)).all():
        raise ValueError("Supply finite features in the fitted feature order.")
    transformed = model.named_steps["scaler"].transform(model.named_steps["imputer"].transform(X))
    return model.named_steps["gpr"].predict(transformed, return_std=True)


def gpr_uncertainty_split(model: Pipeline, std):
    """Split the GPR predictive SD into (epistemic SD per row, aleatoric SD).

    Aleatoric = the fitted white-noise SD in target units (noise level x the training-target variance used by
    normalize_y); epistemic = sqrt(total variance - noise variance), clipped at 0. Reads the private sklearn
    attribute _y_train_std (scikit-learn 1.7), so this is the only place that does.
    """
    estimator = model.named_steps["gpr"]
    noise = float(estimator.kernel_.k2.noise_level) * float(np.squeeze(estimator._y_train_std)) ** 2
    std = np.asarray(std, dtype=float)
    return np.sqrt(np.clip(std ** 2 - noise, 0, None)), np.sqrt(noise)


def fit_predict_gpr(train: pd.DataFrame, test: pd.DataFrame, features, target=None, *, settings=None, y=None,
                    z: float = INTERVAL_Z, observed=None) -> dict:
    """Fit a fresh GPR on ``train`` (target column ``target``, or the values ``y``) and predict ``test``.

    Returns predicted, prediction_std, lower_95 / upper_95 (predicted -/+ z SD), sigma_epistemic and sigma_aleatoric
    (gpr_uncertainty_split), and logpdf of ``observed`` under the Gaussian predictive law when ``observed`` is given.
    """
    model = build_gpr(settings)
    fit_gpr(model, train[features], train[target] if y is None else y)
    mean, std = (np.asarray(v, dtype=float) for v in predict_gpr(model, test[features]))
    epistemic, aleatoric = gpr_uncertainty_split(model, std)
    out = {"predicted": mean, "prediction_std": std, "lower_95": mean - z * std, "upper_95": mean + z * std,
           "sigma_epistemic": epistemic, "sigma_aleatoric": np.full(len(mean), aleatoric)}
    if observed is not None:
        out["logpdf"] = stats.norm.logpdf(np.asarray(observed, dtype=float), mean, std)
    return out


def grouped_gpr_predictions(
    data: pd.DataFrame,
    features: list[str],
    *,
    target: str,
    group_column: str,
    model_settings: dict | None = None,
    metadata_columns=(),
    always_excluded_training_groups=(),
    evaluation_groups=None,
):
    """Leave one complete group out: a fresh model per held-out group, out-of-fold predictions for that group.

    Returns (predictions, fit_audit). ``predictions`` has observed, predicted, prediction_std and held_out_group.
    ``always_excluded_training_groups`` removes groups from every training set (not predicted unless listed in
    ``evaluation_groups``).
    """
    group_text = data[group_column].astype(str)
    held_groups = sorted(group_text.unique() if evaluation_groups is None else evaluation_groups)
    excluded = {str(value) for value in always_excluded_training_groups}
    prediction_rows, audit_rows = [], []
    for held_out in held_groups:
        held_out = str(held_out)
        test = data.loc[group_text.eq(held_out)].copy()
        training = data.loc[~group_text.eq(held_out) & ~group_text.isin(excluded)].copy()
        if test.empty:
            raise ValueError(f"No observations found for held-out group {held_out!r}.")
        if held_out in set(training[group_column].astype(str)):
            raise AssertionError("Held-out observations entered the training data.")
        model = build_gpr(model_settings)
        fitting = fit_gpr(model, training[features], training[target])
        prediction, prediction_std = predict_gpr(model, test[features])
        columns = list(dict.fromkeys([group_column, *metadata_columns]))
        fold = test[columns].copy()
        fold["held_out_group"] = held_out
        fold["observed"] = test[target].to_numpy(float)
        fold["predicted"] = prediction
        fold["prediction_std"] = prediction_std
        prediction_rows.append(fold)
        audit_rows.append({
            "held_out_group": held_out,
            "n_training": len(training),
            "n_test": len(test),
            "n_features": len(features),
            "features": ";".join(features),
            "training_groups": ";".join(sorted(training[group_column].astype(str).unique())),
            "always_excluded_training_groups": ";".join(sorted(excluded)),
            **fitting,
        })
    return pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(audit_rows)


def add_intervals(predictions: pd.DataFrame, z: float = INTERVAL_Z) -> pd.DataFrame:
    """Add the 95 % interval (predicted +- 1.96 SD)."""
    result = predictions.copy()
    result["lower_95"] = result["predicted"] - z * result["prediction_std"]
    result["upper_95"] = result["predicted"] + z * result["prediction_std"]
    return result


def prediction_statistics(frame: pd.DataFrame, *, observed="observed", predicted="predicted", std="prediction_std"):
    """n, Pearson r, R2 (1 - SSE/SST), RMSE, MAE, bias (predicted - observed) and 95 % interval coverage."""
    y = pd.to_numeric(frame[observed], errors="raise").to_numpy(float)
    p = pd.to_numeric(frame[predicted], errors="raise").to_numpy(float)
    coverage = np.nan
    if std in frame:
        sigma = pd.to_numeric(frame[std], errors="coerce").to_numpy(float)
        valid = np.isfinite(sigma)
        if valid.any():
            coverage = metrics.interval_coverage(y[valid], *metrics.gaussian_interval(p[valid], sigma[valid], INTERVAL_Z))
    return {
        "n": len(frame), "pearson_r": metrics.pearson_r(y, p), "r2": metrics.r2(y, p),
        "rmse": metrics.rmse(y, p), "mae": metrics.mae(y, p), "bias": metrics.bias(y, p),
        "nominal_95_interval_coverage": coverage,
    }


def metrics_by_window(frame: pd.DataFrame, *, time_column="time_h", split_hour=6) -> pd.DataFrame:
    """Statistics for all samples, before and from ``split_hour``."""
    time = pd.to_numeric(frame[time_column])
    masks = {"all": np.ones(len(frame), dtype=bool), f"before_{split_hour:g}h": time.lt(split_hour),
             f"from_{split_hour:g}h": time.ge(split_hour)}
    return pd.DataFrame([{"window": label, **prediction_statistics(frame.loc[mask])} for label, mask in masks.items()])


def regression_metrics(frame: pd.DataFrame, observed="observed", predicted="predicted") -> dict:
    """n, Pearson r, RMSE, MAE and bias (predicted - observed)."""
    y = pd.to_numeric(frame[observed], errors="raise").to_numpy(float)
    p = pd.to_numeric(frame[predicted], errors="raise").to_numpy(float)
    return {"n": len(y), "pearson_r": metrics.pearson_r(y, p), "rmse": metrics.rmse(y, p),
            "mae": metrics.mae(y, p), "bias": metrics.bias(y, p)}


def prediction_summary(frame: pd.DataFrame) -> dict:
    """Overall statistics of out-of-fold predictions (needs group_id): adds n_cultivations, negative predictions,
    nominal 95 % coverage and the mean width of the 95 % interval."""
    y, p = frame.observed.to_numpy(float), frame.predicted.to_numpy(float)
    sd = frame.prediction_std.to_numpy(float)
    lower, upper = metrics.gaussian_interval(p, sd, INTERVAL_Z)
    return dict(n=len(y), n_cultivations=frame.group_id.nunique(), pearson_r=metrics.pearson_r(y, p),
                r2=metrics.r2(y, p) if len(y) > 1 else np.nan, rmse=metrics.rmse(y, p), mae=metrics.mae(y, p),
                bias=metrics.bias(y, p), n_negative_predictions=int((p < 0).sum()),
                nominal_95_coverage=metrics.interval_coverage(y, lower, upper),
                mean_interval_width=metrics.mean_interval_width(lower, upper))
