"""Prediction metrics for Table S2."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flowpcn import metrics


def prediction_metrics(table: pd.DataFrame) -> dict[str, float]:
    """n, Pearson r, R2, RMSE, MAE, bias and nominal 95 % coverage of held out GPR predictions.

    R2 = 1 - sum of squared residuals / total sum of squares around the mean of the observed values;
    residual = predicted - observed; coverage = share of samples with the observed value inside
    predicted +- 1.96 x predictive SD.
    """
    observed = pd.to_numeric(table["observed"], errors="raise").to_numpy(float)
    predicted = pd.to_numeric(table["predicted"], errors="raise").to_numpy(float)
    sd = pd.to_numeric(table["prediction_std"], errors="raise").to_numpy(float)
    return {
        "n": int(len(table)),
        "r": metrics.pearson_r(observed, predicted),
        "R²": metrics.r2(observed, predicted),
        "RMSE": metrics.rmse(observed, predicted),
        "MAE": metrics.mae(observed, predicted),
        "Bias": metrics.bias(observed, predicted),
        "95 % coverage": metrics.interval_coverage(observed, *metrics.gaussian_interval(predicted, sd, metrics.Z95_ROUNDED)),
    }
