"""Model helpers shared by the tests: the GPR and EpICL behind one interface, grouped predictions, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flowpcn.gpr import build_gpr, fit_gpr, predict_gpr

TARGET = "target_pcn"
MODELS = ["gpr", pytest.param("epicl", marks=pytest.mark.epicl)]  # parametrize over both models
DOMAINS = ["flask", "reactor"]


def gpr_fit_predict(train, test, features, settings, target=TARGET) -> dict:
    """Fit the paper GPR on ``train`` and predict ``test`` (mean, SD, 95 % interval as flowpcn.gpr)."""
    model = build_gpr(settings)
    fit_gpr(model, train[features], train[target])
    mean, std = predict_gpr(model, test[features])
    return {"predicted": np.asarray(mean, float), "prediction_std": np.asarray(std, float),
            "lower_95": mean - 1.96 * std, "upper_95": mean + 1.96 * std, "model": model}


def epicl_fit_predict(train, test, features, settings, target=TARGET) -> dict:
    """EpICL with the training rows as context (ML.functions.epicl_transfer.fit_predict, as ML/18)."""
    from ML.functions import epicl_transfer as ep

    out = ep.fit_predict(train, test, features, target, settings, joint=False)
    return {k: np.asarray(out[k], float) for k in
            ("predicted", "prediction_std", "lower_95", "upper_95", "mean_lower_95", "mean_upper_95",
             "sigma_epistemic", "sigma_aleatoric")}


def grouped_predictions(fit_predict_fn, model_name, data, features, *, fast=False, target=TARGET,
                        groups=None, group_column="group_id") -> pd.DataFrame:
    """Leave each group out once; one row per held-out sample with observed, predicted and SD."""
    frames = []
    for held_out in sorted(data[group_column].unique()) if groups is None else groups:
        test = data.loc[data[group_column].eq(held_out)]
        train = data.loc[data[group_column].ne(held_out)]
        out = fit_predict_fn(model_name, train, test, features, fast=fast, target=target)
        frame = test[["sample_id", "group_id", "time_h"]].copy()
        frame["held_out_group"] = held_out
        frame["observed"] = test[target].to_numpy(float)
        for key, value in out.items():
            if key != "model":
                frame[key] = value
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def rmse(observed, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(predicted, float) - np.asarray(observed, float)) ** 2)))


def r2(observed, predicted) -> float:
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    return float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))
