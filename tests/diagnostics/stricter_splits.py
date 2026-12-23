"""Diagnostic (not a pass/fail test): how optimistic is leave-one-cultivation/run-out validation?

In the paper's validation, a held-out flask cultivation keeps its sister replicates of the same construct in training
(same plasmid, same size feature, same measurement batches), and a held-out reactor run keeps the three runs that were
cultivated in parallel with it (same experiment, same calibration). This script repeats the validation with stricter
groups and reports the accuracy of both:
  flask    leave one cultivation out (paper)  vs  leave one construct out (6 constructs; all its cultivations held out)
  reactor  leave one run out (paper)          vs  leave one experiment out (Bioreactor2 / Bioreactor4)
Usage: python tests/diagnostics/stricter_splits.py   (GPR always; EpICL too when the epicl package is installed)
Output: results/tables/review_stricter_splits/stricter_splits.csv (+ predictions).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG, ResultDirectories, load_flask, load_reactor  # noqa: E402
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort, load_reactor_v04_cohort_from_release  # noqa: E402
from tests.helpers import epicl_fit_predict, gpr_fit_predict  # noqa: E402

GPR_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
EPICL = json.loads((CONFIG / "epicl.json").read_text(encoding="utf-8"))["epicl"]
MODELS = {"GPR": lambda tr, te, f: gpr_fit_predict(tr, te, f, GPR_CONFIG["model"])}
if importlib.util.find_spec("epicl"):
    MODELS["EpICL"] = lambda tr, te, f: epicl_fit_predict(tr, te, f, EPICL)


def holdout(data, features, split_column, model):
    frames = []
    for held_out in sorted(data[split_column].unique()):
        train, test = data.loc[data[split_column].ne(held_out)], data.loc[data[split_column].eq(held_out)]
        assert set(train["group_id"]).isdisjoint(test["group_id"])
        out = model(train, test, features)
        frames.append(test[list(dict.fromkeys(["sample_id", "group_id", "time_h", split_column]))].assign(
            held_out=held_out, observed=test["target_pcn"].to_numpy(float), predicted=out["predicted"],
            lower_95=out["lower_95"], upper_95=out["upper_95"]))
    return pd.concat(frames, ignore_index=True)


def statistics(p):
    y, yhat = p["observed"].to_numpy(float), p["predicted"].to_numpy(float)
    high = y >= 100
    return {"n": len(p), "pearson_r": float(np.corrcoef(y, yhat)[0, 1]), "rmse": float(np.sqrt(np.mean((yhat - y) ** 2))),
            "mae": float(np.mean(np.abs(yhat - y))), "rmse_pcn_ge_100": float(np.sqrt(np.mean((yhat - y)[high] ** 2))),
            "coverage_95": float(np.mean((y >= p["lower_95"]) & (y <= p["upper_95"])))}


def main():
    flask, _, flask_features = load_flask_v04_1_cohort(load_flask(), GPR_CONFIG)
    reactor, _, reactor_features = load_reactor_v04_cohort_from_release(load_reactor(), GPR_CONFIG)
    cases = [("flask", flask, flask_features, "group_id", "leave one cultivation out (paper)"),
             ("flask", flask, flask_features, "construct_id", "leave one construct out"),
             ("reactor", reactor, reactor_features, "group_id", "leave one run out (paper)"),
             ("reactor", reactor, reactor_features, "experiment", "leave one experiment out")]
    results = ResultDirectories.for_analysis("review_stricter_splits")
    rows, predictions = [], []
    for model_name, model in MODELS.items():
        for domain, data, features, column, label in cases:
            p = holdout(data, features, column, model).assign(model=model_name, domain=domain, split=label)
            predictions.append(p)
            rows.append({"model": model_name, "domain": domain, "split": label, **statistics(p)})
            by_group = p.groupby("held_out").apply(lambda g: pd.Series(statistics(g)), include_groups=False)
            for held_out, s in by_group.iterrows():
                rows.append({"model": model_name, "domain": domain, "split": f"{label}: {held_out}", **s.to_dict()})
            print(f"{model_name:6s} {domain:8s} {label:36s} RMSE {rows[-len(by_group) - 1]['rmse']:7.1f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(results.tables / "stricter_splits.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(results.tables / "stricter_split_predictions.csv", index=False)
    print(table.loc[~table["split"].str.contains(":")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
