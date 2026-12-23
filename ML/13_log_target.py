"""PCN vs ln(PCN) as the model target, GPR and EpICL, with the focus on accuracy at HIGH PCN. Exploratory side analysis.

Why: on the PCN scale the GPR predicts negative PCN for 8-10 % of samples and both models put interval mass below zero.
A log target makes predictions and intervals positive by construction, but it can cost accuracy at high PCN (errors
are fitted in relative terms, and exp(mean of ln PCN) is the MEDIAN, which lies below the mean for skewed laws).
Variants (all scored on the PCN scale): PCN target; log target back-transformed with the median; log target with the
mean (GPR: lognormal mean exp(mu + s^2/2); EpICL: mean of the central 99.5 % of the law, because exp of a Student-t
tail has no finite mean). Intervals: exp of the log-scale interval. NLL on the PCN scale (log density of ln y - ln y).
Tasks: flask LOCO (V04.1, 23 features), reactor LORO with 22 features (DNA + scatter + growth) and 26 (full reactor).
Run-level bootstrap (2000 draws, cultivations/runs resampled) for the change in RMSE, overall and for PCN >= 100.
Usage: python ML/13_log_target.py   (env fcm_epicl). Outputs: results/tables/13_log_target/.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask, load_reactor
from flowpcn.gpr import fit_predict_gpr
from flowpcn.metrics import Z95
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort, load_reactor_v04_cohort_from_release
from ML.functions import epicl_transfer as ep

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
EPICL = json.loads((CONFIG_DIR / "epicl.json").read_text(encoding="utf-8"))["epicl"]
TARGET, Z, HIGH, LOW = "target_pcn", Z95, 100.0, 10.0
flask, _, FLASK_FEATURES = load_flask_v04_1_cohort(load_flask(), CONFIG)
reactor, _, _ = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
R22 = CONFIG["scatter"] + CONFIG["dna"] + CONFIG["biomass"]
TASKS = [("flask LOCO, 23 features", flask, FLASK_FEATURES), ("reactor LORO, 22 features", reactor, R22),
         ("reactor LORO, 26 features", reactor, R22 + CONFIG["reactor_process"])]
REFERENCE = {("flask LOCO, 23 features", "GPR | PCN"): 122.376984, ("reactor LORO, 22 features", "GPR | PCN"): 34.471612,
             ("reactor LORO, 26 features", "GPR | PCN"): 36.066537, ("flask LOCO, 23 features", "EpICL | PCN"): 109.762,
             ("reactor LORO, 22 features", "EpICL | PCN"): 39.501, ("reactor LORO, 26 features", "EpICL | PCN"): 39.624}


# %% Fit all variants on identical grouped folds
def gpr(train, test, features, y_train):
    """GPR mean and total predictive SD, plus the epistemic SD: total variance minus the fitted white-noise variance
    (the GPR's aleatoric part, constant by construction), all in the units of y_train."""
    out = fit_predict_gpr(train, test, features, y=y_train, settings=CONFIG["model"])
    return out["predicted"], out["prediction_std"], out["sigma_epistemic"]


rows = []
for task, data, features in TASKS:
    t0 = time.time()
    for held_out in sorted(data["group_id"].unique()):
        train, test = data.loc[data["group_id"].ne(held_out)], data.loc[data["group_id"].eq(held_out)]
        y = test[TARGET].to_numpy(float)
        meta = test[["sample_id", "group_id", "time_h"]].assign(task=task, observed=y)

        # mean_lower/upper_95 = 95 % interval of the model's mean function (epistemic only); lower/upper_95 = the
        # predictive interval of a new measurement (epistemic + aleatoric). epistemic_share = epistemic variance /
        # total variance, in the model's own units (PCN, or ln PCN for log targets)
        m, s, s_e = gpr(train, test, features, train[TARGET])
        rows.append(meta.assign(variant="GPR | PCN", predicted=m, lower_95=m - Z * s, upper_95=m + Z * s,
                                mean_lower_95=m - Z * s_e, mean_upper_95=m + Z * s_e, epistemic_share=s_e ** 2 / s ** 2,
                                logpdf=stats.norm.logpdf(y, m, s)))
        m, s, s_e = gpr(train, test, features, np.log(train[TARGET]))
        common = dict(lower_95=np.exp(m - Z * s), upper_95=np.exp(m + Z * s), mean_lower_95=np.exp(m - Z * s_e),
                      mean_upper_95=np.exp(m + Z * s_e), epistemic_share=s_e ** 2 / s ** 2,
                      logpdf=stats.norm.logpdf(np.log(y), m, s) - np.log(y))
        rows.append(meta.assign(variant="GPR | log, median", predicted=np.exp(m), **common))
        rows.append(meta.assign(variant="GPR | log, mean", predicted=np.exp(m + s ** 2 / 2), **common))

        e = ep.fit_predict(train, test, features, TARGET, EPICL, joint=False)
        rows.append(meta.assign(variant="EpICL | PCN", predicted=e["predicted"], lower_95=e["lower_95"],
                                upper_95=e["upper_95"], mean_lower_95=e["mean_lower_95"], mean_upper_95=e["mean_upper_95"],
                                epistemic_share=e["sigma_epistemic"] ** 2 / e["prediction_std"] ** 2, logpdf=e["logpdf"]))
        e = ep.fit_predict_log(train, test, features, TARGET, EPICL)
        common = dict(lower_95=e["lower_95"], upper_95=e["upper_95"], mean_lower_95=e["mean_lower_95"],
                      mean_upper_95=e["mean_upper_95"],
                      epistemic_share=e["sigma_epistemic_log"] ** 2 / e["prediction_std_log"] ** 2, logpdf=e["logpdf"])
        rows.append(meta.assign(variant="EpICL | log, median", predicted=e["median"], **common))
        rows.append(meta.assign(variant="EpICL | log, mean", predicted=e["mean_approx"], **common))
    print(f"{task}: {time.time() - t0:.0f} s", flush=True)
pred = pd.concat(rows, ignore_index=True)
VARIANTS = list(pred["variant"].unique())


# %% Metrics on the PCN scale, overall and by PCN level
def metrics(d):
    err = d["predicted"] - d["observed"]
    hi, lo = d["observed"].ge(HIGH), d["observed"].lt(LOW)
    inside = (d["observed"] >= d["lower_95"]) & (d["observed"] <= d["upper_95"])
    sst = float(((d["observed"] - d["observed"].mean()) ** 2).sum())
    return {"n": len(d), "rmse": float(np.sqrt((err ** 2).mean())), "r2": 1 - float((err ** 2).sum()) / sst,
            "n_high": int(hi.sum()), "rmse_high": float(np.sqrt((err[hi] ** 2).mean())), "bias_high": float(err[hi].mean()),
            "median_rel_error_low": float((err[lo].abs() / d.loc[lo, "observed"]).median()),
            "coverage_95": float(inside.mean()), "coverage_95_high": float(inside[hi].mean()),
            "interval_width_high": float((d["upper_95"] - d["lower_95"])[hi].mean()),
            "nll": float(-d["logpdf"].mean()), "nll_high": float(-d.loc[hi, "logpdf"].mean()),
            "nll_low": float(-d.loc[lo, "logpdf"].mean()),
            "epistemic_share_median": float(d["epistemic_share"].median()),
            "epistemic_share_median_high": float(d.loc[hi, "epistemic_share"].median()),
            "negative_predictions": float((d["predicted"] < 0).mean()), "lower_95_below_0": float((d["lower_95"] < 0).mean())}


table = pd.DataFrame([{"task": t, "variant": v, **metrics(d)} for (t, v), d in pred.groupby(["task", "variant"], sort=False)])
for (task, variant), ref in REFERENCE.items():  # PCN-scale variants must reproduce ML/01, ML/03 and ML/09
    got = table.loc[table["task"].eq(task) & table["variant"].eq(variant), "rmse"].item()
    assert abs(got - ref) < 1e-2, (task, variant, got, ref)


# %% Run-level bootstrap of RMSE changes (overall and PCN >= 100) against the same model's PCN variant and the current GPR
rng = np.random.default_rng(42)
boot = []
for task, sub in pred.groupby("task", sort=False):
    groups = np.array(sorted(sub["group_id"].unique()))
    sums = {}
    for (v, g), d in sub.groupby(["variant", "group_id"]):
        e2, hi = (d["predicted"] - d["observed"]) ** 2, d["observed"].ge(HIGH)
        sums[(v, g)] = (e2.sum(), len(d), e2[hi].sum(), hi.sum())
    draws = rng.integers(0, len(groups), size=(2000, len(groups)))

    def rmse_draws(v, high):
        a = np.array([[sums[(v, g)][2 if high else 0], sums[(v, g)][3 if high else 1]] for g in groups])
        tot = a[draws].sum(axis=1)
        return np.sqrt(tot[:, 0] / np.maximum(tot[:, 1], 1))

    for v in VARIANTS:
        for base in {v.split(" |")[0] + " | PCN", "GPR | PCN"} - {v}:
            for high in (False, True):
                diff = rmse_draws(v, high) - rmse_draws(base, high)
                boot.append({"task": task, "variant": v, "versus": base, "scope": "PCN >= 100" if high else "all",
                             "rmse_change_median": float(np.median(diff)),
                             "ci95_low": float(np.percentile(diff, 2.5)), "ci95_high": float(np.percentile(diff, 97.5))})
boot = pd.DataFrame(boot)

pd.set_option("display.width", 250)
cols = ["task", "variant", "rmse", "rmse_high", "bias_high", "median_rel_error_low", "coverage_95", "coverage_95_high",
        "interval_width_high", "nll", "nll_high", "negative_predictions", "lower_95_below_0"]
print(table[cols].round(3).to_string(index=False))
print(boot.round(1).to_string(index=False))
pred.to_csv(RESULTS.tables / "holdout_predictions.csv", index=False)
table.to_csv(RESULTS.tables / "metrics_pcn_vs_log.csv", index=False)
boot.to_csv(RESULTS.tables / "bootstrap_rmse_change.csv", index=False)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("flask", "flask_master.xlsx"), release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json", CONFIG_DIR / "epicl.json"])
