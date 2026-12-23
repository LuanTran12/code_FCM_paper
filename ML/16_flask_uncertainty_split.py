"""Epistemic vs aleatoric uncertainty in the leave-one-cultivation-out design (flask), EpICL vs GPR.

Flask V04.1 cohort, 23 features (incl. plasmid size), PCN target. Flask counterpart of ML/19 and ML/20 (reactor).
A) Per left-out cultivation (trained on the other 20): mean epistemic and aleatoric SD over the cultivation's samples
   and the median epistemic share. EpICL-small from ML/09; GPR from ML/13 (epistemic = total variance minus the fitted
   white-noise variance; aleatoric = that white noise). No new fits.
B) Learning curve: each cultivation held out, nested random orders of the other 20 (5 orders, seed of
   config/learning_curve.json + index of the held-out cultivation), trained on the first k, k in K_GRID. EpICL-small and GPR
   are fitted here. Check: k = 20 is leave one cultivation out and must reproduce ML/09 (EpICL) and ML/01 (GPR).
Usage: python ML/16_flask_uncertainty_split.py   (env fcm_epicl, ~40 min). Outputs: results/tables/16_flask_uncertainty_split/.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask
from flowpcn.gpr import fit_predict_gpr
from flowpcn.metrics import Z95
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort
from ML.functions.learning_curve_splits import learning_curve_splits
from ML.functions import epicl_transfer as ep

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
TABLES = CODE_ROOT / "results/tables"
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
PROTOCOL = json.loads((CONFIG_DIR / "learning_curve.json").read_text(encoding="utf-8"))
EPICL = json.loads((CONFIG_DIR / "epicl.json").read_text(encoding="utf-8"))["epicl"]
Z, TARGET = Z95, "target_pcn"
K_GRID, N_PERM = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20], 5
flask, _, F = load_flask_v04_1_cohort(load_flask(), CONFIG)
flask = flask.reset_index(drop=True)
GROUPS = sorted(flask["group_id"].unique())
assert len(GROUPS) == 21 and max(K_GRID) == len(GROUPS) - 1


def gpr(train, test):
    out = fit_predict_gpr(train, test, F, TARGET, settings=CONFIG["model"])
    return out["predicted"], out["prediction_std"], out["sigma_epistemic"], out["sigma_aleatoric"][0]


# %% A) per left-out cultivation, all 20 others in training (no new fits)
e = pd.read_csv(TABLES / "09_epicl_in_domain/holdout_predictions.csv").query(
    "model == 'EpICL-small' and scope == 'flask LOCO'")
e = e.assign(model="EpICL", sd_epi=e["sigma_epistemic"], sd_ale=e["sigma_aleatoric"], sd_tot=e["prediction_std"])
g = pd.read_csv(TABLES / "13_log_target/holdout_predictions.csv").query(
    "variant == 'GPR | PCN' and task == 'flask LOCO, 23 features'")
g = g.assign(model="GPR", sd_tot=(g["upper_95"] - g["lower_95"]) / (2 * Z),
             sd_epi=(g["mean_upper_95"] - g["mean_lower_95"]) / (2 * Z))
g["sd_ale"] = np.sqrt(np.clip(g["sd_tot"] ** 2 - g["sd_epi"] ** 2, 0, None))
cols = ["model", "group_id", "observed", "predicted", "sd_epi", "sd_ale", "sd_tot"]
a = pd.concat([e[cols], g[cols]], ignore_index=True)
a["share"] = a["sd_epi"] ** 2 / a["sd_tot"] ** 2
a["sq_err"] = (a["predicted"] - a["observed"]) ** 2
per_run = (a.groupby(["model", "group_id"])
           .agg(n=("observed", "size"), mean_pcn=("observed", "mean"), max_pcn=("observed", "max"),
                mse=("sq_err", "mean"), sd_epistemic=("sd_epi", "mean"), sd_aleatoric=("sd_ale", "mean"),
                epistemic_share=("share", "median")).reset_index())
per_run["rmse"] = np.sqrt(per_run.pop("mse"))
per_run = per_run.merge(flask.groupby("group_id")[["construct_id", "plasmid_size_kbp"]].first().reset_index(),
                        on="group_id")
per_run.to_csv(RESULTS.tables / "per_left_out_cultivation.csv", index=False)
print(per_run.round(2).to_string(index=False), flush=True)

# %% B) learning curve over the number of training cultivations
cache, rows, start = {}, [], time.time()
for outer, held_out in enumerate(GROUPS):
    test = flask.loc[flask["group_id"].eq(held_out)]
    for permutation, k, train_runs in learning_curve_splits(GROUPS, held_out, N_PERM, PROTOCOL["seed"] + outer,
                                                               k_values=K_GRID):
        key = (held_out, frozenset(train_runs))
        if key not in cache:
            train = flask.loc[flask["group_id"].isin(train_runs)]  # master row order, as in ML/01 and ML/09
            o = ep.fit_predict(train, test, F, TARGET, EPICL, joint=False)
            gm, gs, gse, gn = gpr(train, test)
            cache[key] = (o, (gm, gs, gse, gn))
        o, (gm, gs, gse, gn) = cache[key]
        base = test[["sample_id", "group_id", "time_h"]].assign(k=k, permutation=permutation,
                                                                observed=test[TARGET].to_numpy(float))
        rows.append(base.assign(model="EpICL", predicted=o["predicted"], sd_tot=o["prediction_std"],
                                sd_epi=o["sigma_epistemic"], sd_ale=o["sigma_aleatoric"]))
        rows.append(base.assign(model="GPR", predicted=gm, sd_tot=gs, sd_epi=gse, sd_ale=gn))
    print(f"{held_out}: {len(cache)} fit pairs, {time.time() - start:.0f} s", flush=True)
pred = pd.concat(rows, ignore_index=True)
pred["share"] = pred["sd_epi"] ** 2 / pred["sd_tot"] ** 2

# check: k = 20 reproduces leave one cultivation out (ML/09 EpICL, ML/01 GPR)
full = pred.query("k == 20 and permutation == 0")
ref_e = pd.read_csv(TABLES / "09_epicl_in_domain/holdout_predictions.csv").query(
    "model == 'EpICL-small' and scope == 'flask LOCO'")[["sample_id", "predicted"]]
ref_g = pd.read_csv(TABLES / "01_flask_gpr_loco/cultivation_holdout_predictions.csv")[["sample_id", "predicted"]]
for model, ref in (("EpICL", ref_e), ("GPR", ref_g)):
    j = full.query("model == @model").merge(ref, on="sample_id", suffixes=("", "_ref"), validate="one_to_one")
    diff = float((j["predicted"] - j["predicted_ref"]).abs().max())
    print(f"k = 20 vs leave-one-cultivation-out reference ({model}): max abs difference {diff:.2e} (n = {len(j)})")
    assert len(j) == len(flask) and diff < 1e-4

pred["sq_err"] = (pred["predicted"] - pred["observed"]) ** 2
curve = (pred.groupby(["model", "k", "permutation", "group_id"])
         .agg(sd_epistemic=("sd_epi", "mean"), sd_aleatoric=("sd_ale", "mean"), share=("share", "median"),
              mse=("sq_err", "mean")).reset_index())
curve["rmse"] = np.sqrt(curve.pop("mse"))
q = lambda level: (lambda x: x.quantile(level))  # noqa: E731
summary = (curve.groupby(["model", "k"])
           .agg(sd_epistemic_median=("sd_epistemic", "median"), sd_epistemic_q25=("sd_epistemic", q(.25)),
                sd_epistemic_q75=("sd_epistemic", q(.75)), sd_aleatoric_median=("sd_aleatoric", "median"),
                sd_aleatoric_q25=("sd_aleatoric", q(.25)), sd_aleatoric_q75=("sd_aleatoric", q(.75)),
                share_median=("share", "median"), share_q25=("share", q(.25)), share_q75=("share", q(.75)),
                n=("share", "size")).reset_index())
pd.set_option("display.width", 250)
print(summary[["model", "k", "sd_epistemic_median", "sd_aleatoric_median", "share_median"]].round(2).to_string(index=False))
pred.to_csv(RESULTS.tables / "learning_curve_predictions.csv", index=False)
curve.to_csv(RESULTS.tables / "learning_curve_by_cultivation.csv", index=False)
summary.to_csv(RESULTS.tables / "learning_curve_summary.csv", index=False)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("flask", "flask_master.xlsx")], configs=[CONFIG_DIR / "gpr.json", CONFIG_DIR / "epicl.json", CONFIG_DIR / "learning_curve.json"])
