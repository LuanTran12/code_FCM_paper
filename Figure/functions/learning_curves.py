"""Learning curves of error and uncertainty: RMSE, epistemic SD and aleatoric SD vs the number of training groups.

Flask: ML/16_flask_uncertainty_split.py (learning_curve_predictions.csv, EpICL and GPR, 23 features; each of the 21
cultivations held out, trained on k of the other 20, 5 random orders per held-out cultivation, k = 1 to 20).
Reactor: ML/19 (EpICL) and ML/20 (GPR), the 26 features of Fig 6; each of the 8 runs held out, trained on k of the
other 7, 10 random orders, k = 1 to 7. The largest k is the leave-one-out model of the paper.
EpICL: its own split (sigma^2 = sigma_e^2 + sigma_a^2). GPR (ML/16, ML/20): aleatoric = the fitted white noise,
epistemic = the posterior SD of the fitted function (predictive variance minus the white noise).
curve(): per (k, random order, held-out group) the root-mean-square over the held-out samples of the error and of
each SD part, then per k the median and interquartile range over held-out groups and random orders.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TABLES = Path(__file__).resolve().parents[2] / "results/tables"
REACTOR_SOURCE = {"EpICL": "19_epicl_reactor_learning_curve", "GPR": "20_gpr_reactor_learning_curve"}


def load_learning_curves(model: str) -> dict[str, pd.DataFrame]:
    """{'flask': ..., 'reactor': ...}: held-out predictions per k and random order of `model` ('EpICL' or 'GPR')."""
    flask = pd.read_csv(TABLES / "16_flask_uncertainty_split/learning_curve_predictions.csv")
    flask = flask.loc[flask["model"].eq(model)].rename(
        columns={"sd_epi": "sigma_epistemic", "sd_ale": "sigma_aleatoric", "sd_tot": "prediction_std"})
    reactor = pd.read_csv(TABLES / REACTOR_SOURCE[model] / "learning_curve_predictions.csv")
    assert flask.groupby(["k", "permutation"]).size().eq(210).all()
    assert reactor.groupby(["k", "permutation"]).size().eq(122).all()
    return {"flask": flask, "reactor": reactor}


def curve(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per held-out group, summary per k) of the RMSE, the SD parts and the epistemic share of the variance."""
    d = d.assign(sq_err=(d["predicted"] - d["observed"]) ** 2, epi2=d["sigma_epistemic"] ** 2,
                 ale2=d["sigma_aleatoric"] ** 2, tot2=d["prediction_std"] ** 2)
    per = d.groupby(["k", "permutation", "group_id"])[["sq_err", "epi2", "ale2", "tot2"]].mean().reset_index()
    per["rmse"], per["sd_epistemic"], per["sd_aleatoric"], per["sd_total"] = (
        np.sqrt(per[c]) for c in ("sq_err", "epi2", "ale2", "tot2"))
    per["epistemic_share"] = per["epi2"] / per["tot2"]
    q = lambda level: (lambda x: x.quantile(level))  # noqa: E731
    out = per.groupby("k").agg(**{f"{c}_{s}": (c, f) for c in ("rmse", "sd_epistemic", "sd_aleatoric", "sd_total",
                                                                "epistemic_share")
                                  for s, f in (("median", "median"), ("q25", q(.25)), ("q75", q(.75)))})
    return per, out.reset_index()
