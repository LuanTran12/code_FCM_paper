"""Grouped reactor evaluation and permutation importance for Supplement S8."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flowpcn.gpr import build_gpr, fit_gpr, predict_gpr, prediction_statistics


def reactor_evaluation_rows(frame, *, group_column="group_id", time_column="time_h"):
    """Return the all-run evaluation rows without changing training data."""
    group = frame[group_column].astype(str)
    keep = ~group.eq("R1_Bioreactor4") | frame[time_column].between(2, 14)
    return frame.loc[keep].copy()


def refit_reactor_scenarios(
    data,
    scenarios,
    *,
    target,
    group_column,
    model_settings,
    metadata_columns=(),
):
    """Refit each scenario with complete-run holdouts and the evaluation mask."""
    records = []
    audits = []
    group_key = data[group_column].astype(str)
    groups = sorted(group_key.unique())
    for scenario, features in scenarios.items():
        if not features:
            raise ValueError(f"Scenario {scenario!r} has no predictors")
        for held_out in groups:
            training = data.loc[~group_key.eq(held_out)].copy()
            complete_test = data.loc[group_key.eq(held_out)].copy()
            test = reactor_evaluation_rows(
                complete_test, group_column=group_column, time_column="time_h"
            )
            model = build_gpr(model_settings)
            fit = fit_gpr(model, training[features], training[target])
            mean, std = predict_gpr(model, test[features])
            columns = list(dict.fromkeys([group_column, *metadata_columns]))
            fold = test[columns].copy()
            fold["scenario"] = scenario
            fold["held_out_group"] = held_out
            fold["observed"] = test[target].to_numpy(float)
            fold["predicted"] = mean
            fold["prediction_std"] = std
            records.append(fold)
            audits.append({
                "scenario": scenario,
                "held_out_group": held_out,
                "n_training": len(training),
                "n_complete_held_out_run": len(complete_test),
                "n_evaluated": len(test),
                "n_features": len(features),
                "features": ";".join(features),
                **fit,
            })
    predictions = pd.concat(records, ignore_index=True)
    metrics = pd.DataFrame([
        {"scenario": scenario, **prediction_statistics(rows)}
        for scenario, rows in predictions.groupby("scenario", sort=False)
    ])
    return predictions, metrics, pd.DataFrame(audits)


def grouped_reactor_permutation(
    data,
    features,
    families,
    *,
    target,
    group_column,
    model_settings,
    repeats=30,
    seed=42,
):
    """Jointly permute feature families inside each evaluated held-out run."""
    missing = {
        family: sorted(set(columns) - set(features))
        for family, columns in families.items()
        if set(columns) - set(features)
    }
    if missing:
        raise ValueError(f"Permutation families contain unknown features: {missing}")
    rng = np.random.default_rng(seed)
    group_key = data[group_column].astype(str)
    groups = sorted(group_key.unique())
    baseline_parts = []
    permuted = {(family, repeat): [] for family in families for repeat in range(repeats)}
    fold_rows = []
    for held_out in groups:
        training = data.loc[~group_key.eq(held_out)].copy()
        complete_test = data.loc[group_key.eq(held_out)].copy()
        test = reactor_evaluation_rows(complete_test, group_column=group_column)
        model = build_gpr(model_settings)
        fit_gpr(model, training[features], training[target])
        baseline_mean, baseline_std = predict_gpr(model, test[features])
        observed = test[target].to_numpy(float)
        baseline_fold_rmse = float(np.sqrt(np.mean((baseline_mean - observed) ** 2)))
        baseline_parts.append(pd.DataFrame({
            "group_id": held_out,
            "sample_id": test.sample_id.to_numpy(),
            "time_h": test.time_h.to_numpy(float),
            "observed": observed,
            "predicted": baseline_mean,
            "prediction_std": baseline_std,
        }))
        for family, columns in families.items():
            original = test[columns].to_numpy(copy=True)
            for repeat in range(repeats):
                shuffled = test[features].copy()
                order = rng.permutation(len(test))
                shuffled.loc[:, columns] = original[order]
                mean, _ = predict_gpr(model, shuffled)
                permuted[(family, repeat)].append(mean)
                fold_rmse = float(np.sqrt(np.mean((mean - observed) ** 2)))
                fold_rows.append({
                    "held_out_group": held_out,
                    "feature_family": family,
                    "repeat": repeat,
                    "n_evaluated": len(test),
                    "baseline_rmse": baseline_fold_rmse,
                    "permuted_rmse": fold_rmse,
                    "rmse_increase": fold_rmse - baseline_fold_rmse,
                })
    baseline = pd.concat(baseline_parts, ignore_index=True)
    if len(baseline) != 112:
        raise AssertionError(f"Expected 112 evaluation rows, found {len(baseline)}")
    observed = baseline.observed.to_numpy(float)
    baseline_rmse = float(np.sqrt(np.mean((baseline.predicted.to_numpy(float) - observed) ** 2)))
    repeat_rows = []
    for family in families:
        for repeat in range(repeats):
            predicted = np.concatenate(permuted[(family, repeat)])
            permuted_rmse = float(np.sqrt(np.mean((predicted - observed) ** 2)))
            repeat_rows.append({
                "feature_family": family,
                "repeat": repeat,
                "baseline_rmse": baseline_rmse,
                "permuted_rmse": permuted_rmse,
                "rmse_increase": permuted_rmse - baseline_rmse,
            })
    repeat_table = pd.DataFrame(repeat_rows)
    summary = repeat_table.groupby("feature_family", sort=False).agg(
        baseline_rmse=("baseline_rmse", "first"),
        mean_rmse_increase=("rmse_increase", "mean"),
        sd_rmse_increase=("rmse_increase", "std"),
        positive_importance_fraction=("rmse_increase", lambda x: float((x > 0).mean())),
        n_repeats=("repeat", "nunique"),
    ).reset_index()
    summary["mean_percent_rmse_increase"] = (
        100 * summary.mean_rmse_increase / summary.baseline_rmse
    )
    return baseline, repeat_table, pd.DataFrame(fold_rows), summary

