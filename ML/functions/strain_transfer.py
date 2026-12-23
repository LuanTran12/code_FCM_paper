"""Strain transfer of the fixed flask GPR: one held-out cohort per scenario.

These are small helpers. Scenario definitions, the success rule and all
exports stay visible in the analysis script.
"""
from __future__ import annotations

import json

import numpy as np

from flowpcn.gpr import INTERVAL_Z, build_gpr, fit_gpr, predict_gpr

TIME_LIKE_COLUMNS = (
    "time", "time_h", "cultivation_time_h_source", "time_since_induction_h", "induction",
)


def kernel_bound_flags(kernel, log_tolerance=1e-2):
    """Compare fitted log hyperparameters with their log bounds."""
    names = [h.name for h in kernel.hyperparameters if not h.fixed]
    theta, bounds = kernel.theta, kernel.bounds
    rows = []
    for name, value, (low, high) in zip(names, theta, bounds):
        rows.append(dict(
            hyperparameter=name, value=float(np.exp(value)),
            lower_bound=float(np.exp(low)), upper_bound=float(np.exp(high)),
            at_lower_bound=bool(value - low <= log_tolerance),
            at_upper_bound=bool(high - value <= log_tolerance)))
    return rows


def fit_transfer_scenario(train, test, features, *, target, model_settings, scenario,
                          metadata_columns=(), group_column="group_id"):
    """Fit one model on the training rows and predict the held-out rows."""
    model = build_gpr(model_settings)
    record = fit_gpr(model, train[features], train[target])
    mean, std = predict_gpr(model, test[features])
    columns = list(dict.fromkeys([group_column, *metadata_columns]))
    predictions = test[columns].copy()
    predictions.insert(0, "scenario", scenario)
    predictions["observed"] = test[target].to_numpy(float)
    predictions["predicted"] = mean
    predictions["prediction_std"] = std
    predictions["lower_95"] = mean - INTERVAL_Z * std
    predictions["upper_95"] = mean + INTERVAL_Z * std
    bounds = kernel_bound_flags(model.named_steps["gpr"].kernel_)
    audit = dict(
        scenario=scenario,
        n_train=len(train), n_train_cultivations=train[group_column].nunique(),
        n_held_out=len(test), n_held_out_cultivations=test[group_column].nunique(),
        train_cultivations=";".join(sorted(train[group_column].unique())),
        held_out_cultivations=";".join(sorted(test[group_column].unique())),
        feature_order=";".join(features),
        kernel=record["kernel"],
        kernel_parameters_log=json.dumps(record["kernel_parameters"]),
        log_marginal_likelihood=record["log_marginal_likelihood"],
        n_optimizer_warnings=len(record["warnings"]),
        optimizer_warnings=" | ".join(record["warnings"]),
        kernel_bounds=json.dumps(bounds),
        parameters_at_bound=";".join(
            b["hyperparameter"] + ("@lower" if b["at_lower_bound"] else "@upper")
            for b in bounds if b["at_lower_bound"] or b["at_upper_bound"]),
    )
    return predictions, audit, model
