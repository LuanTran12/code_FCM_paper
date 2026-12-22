"""Prediction metrics for Table S2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def prediction_metrics(table: pd.DataFrame) -> dict[str, float]:
    """n, Pearson r, R2, RMSE, MAE, bias and nominal 95 % coverage of held out GPR predictions.

    R2 = 1 - sum of squared residuals / total sum of squares around the mean of the observed values;
    residual = predicted - observed; coverage = share of samples with the observed value inside
    predicted +- 1.96 x predictive SD.
    """
    observed = pd.to_numeric(table["observed"], errors="raise").to_numpy(float)
    predicted = pd.to_numeric(table["predicted"], errors="raise").to_numpy(float)
    sd = pd.to_numeric(table["prediction_std"], errors="raise").to_numpy(float)
    residual = predicted - observed
    ss_total = np.sum((observed - observed.mean()) ** 2)
    return {
        "n": int(len(table)),
        "r": float(stats.pearsonr(observed, predicted).statistic),
        "R²": float(1 - np.sum(residual ** 2) / ss_total),
        "RMSE": float(np.sqrt(np.mean(residual ** 2))),
        "MAE": float(np.mean(np.abs(residual))),
        "Bias": float(np.mean(residual)),
        "95 % coverage": float(np.mean((observed >= predicted - 1.96 * sd) & (observed <= predicted + 1.96 * sd))),
    }
