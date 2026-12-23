"""GPR reactor learning curve with the paper's reactor features ("Full reactor", 26 features): uncertainty vs data.

Counterpart of ML/19 (EpICL) with the same protocol and splits (config/learning_curve.json): each of the 8 runs
held out, 10 nested random orders of the other 7 runs (numpy default_rng(seed + index of the held-out run)), trained
on the first k runs, k = 1..7. GPR of the paper (config gpr.json, features and fitting as ML/03).
Identical training sets are fitted once. Uncertainty split as in ML/16: aleatoric SD = the fitted white noise (one
value per fitted model), epistemic SD = sqrt(predictive variance - white-noise variance), the posterior SD of the
fitted function. Check: k = 7 is leave one run out and must reproduce ML/03 (Full reactor).
Usage: python ML/20_gpr_reactor_learning_curve.py   (env fcm_paper).
Outputs: results/tables/20_gpr_reactor_learning_curve/.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_reactor
from flowpcn.gpr import build_gpr, fit_gpr, predict_gpr
from flowpcn.metrics import Z95_ROUNDED
from ML.functions.mlgpr_v04_1 import load_reactor_v04_cohort_from_release
from ML.functions.learning_curve_splits import learning_curve_splits

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
PROTOCOL = json.loads((CONFIG_DIR / "learning_curve.json").read_text(encoding="utf-8"))
Z95 = Z95_ROUNDED  # as ML/03
FEATURES = [*CONFIG["scatter"], *CONFIG["dna"], *CONFIG["biomass"], *CONFIG["reactor_process"]]  # as ML/03
reactor, _, cohort_features = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
reactor = reactor.reset_index(drop=True)
assert len(FEATURES) == 26 and set(FEATURES) == set(cohort_features)
RUNS = sorted(reactor["group_id"].unique())


def gpr(train, test):
    model = build_gpr(CONFIG["model"])
    fit_gpr(model, train[FEATURES], train["target_pcn"])
    mean, std = (np.asarray(v, dtype=float) for v in predict_gpr(model, test[FEATURES]))
    est = model.named_steps["gpr"]
    noise = float(est.kernel_.k2.noise_level) * float(np.squeeze(est._y_train_std)) ** 2
    return {"predicted": mean, "prediction_std": std, "lower_95": mean - Z95 * std, "upper_95": mean + Z95 * std,
            "sigma_epistemic": np.sqrt(np.clip(std ** 2 - noise, 0, None)),
            "sigma_aleatoric": np.full(len(mean), np.sqrt(noise))}


cache, rows, start = {}, [], time.time()
for outer, held_out in enumerate(RUNS):
    test = reactor.loc[reactor["group_id"].eq(held_out)]
    for permutation, k, train_runs in learning_curve_splits(RUNS, held_out, PROTOCOL["n_permutations"],
                                                               PROTOCOL["seed"] + outer):
        key = (held_out, frozenset(train_runs))
        if key not in cache:
            cache[key] = gpr(reactor.loc[reactor["group_id"].isin(train_runs)], test)  # master row order, as ML/03
        rows.append(test[["sample_id", "group_id", "time_h"]].assign(
            k=k, permutation=permutation, observed=test["target_pcn"].to_numpy(float), **cache[key]))
    print(f"{held_out}: {len(cache)} fits, {time.time() - start:.0f} s", flush=True)
pred = pd.concat(rows, ignore_index=True)

ref = pd.read_csv(CODE_ROOT / "results/tables/03_reactor_gpr_loo/cultivation_holdout_predictions.csv").query(
    "feature_set == 'Full reactor'")[["sample_id", "predicted", "prediction_std"]]
j = pred.query("k == 7 and permutation == 0").merge(ref, on="sample_id", suffixes=("", "_ref"), validate="one_to_one")
diff = float(max((j["predicted"] - j["predicted_ref"]).abs().max(),
                 (j["prediction_std"] - j["prediction_std_ref"]).abs().max()))
print(f"k = 7 vs leave one run out (ML/03, Full reactor): max abs difference {diff:.2e} (n = {len(j)})")
assert len(j) == len(reactor) and diff < 1e-6
pred.to_csv(RESULTS.tables / "learning_curve_predictions.csv", index=False)
print(f"done in {time.time() - start:.0f} s")
