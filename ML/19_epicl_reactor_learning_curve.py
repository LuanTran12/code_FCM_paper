"""EpICL reactor learning curve with the paper's reactor features ("Full reactor", 26 features): uncertainty vs data.

The paper's reactor model (Fig 6, ML/18 C) uses 26 features. Protocol (config/learning_curve.json): each of the 8
runs held out, 10 nested random orders of the other 7 runs (numpy default_rng(seed 20261202 + index of the held-out
run)), trained on the first k runs, k = 1..7. EpICL-small,
seed 42 (config/epicl.json). Identical training sets are fitted once. Check: k = 7 is leave one run out and
must reproduce ML/18 C (Full reactor).
Output per held-out sample: predicted, predictive SD, 95 % interval, epistemic and aleatoric SD.
Usage: python ML/19_epicl_reactor_learning_curve.py   (env fcm_epicl, ~15 min; run ML/18 first).
Outputs: results/tables/19_epicl_reactor_learning_curve/.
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
from ML.functions.mlgpr_v04_1 import load_reactor_v04_cohort_from_release, reactor_feature_list
from ML.functions import epicl_transfer as ep
from ML.functions.learning_curve_splits import learning_curve_splits

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
PROTOCOL = json.loads((CONFIG_DIR / "learning_curve.json").read_text(encoding="utf-8"))
EPICL = json.loads((CONFIG_DIR / "epicl.json").read_text(encoding="utf-8"))["epicl"]
COLUMNS = ["predicted", "prediction_std", "lower_95", "upper_95", "sigma_epistemic", "sigma_aleatoric"]
reactor, _, FEATURES = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
reactor = reactor.reset_index(drop=True)
assert FEATURES == reactor_feature_list(CONFIG) and len(FEATURES) == 26
RUNS = sorted(reactor["group_id"].unique())

cache, rows, start = {}, [], time.time()
for outer, held_out in enumerate(RUNS):
    test = reactor.loc[reactor["group_id"].eq(held_out)]
    for permutation, k, train_runs in learning_curve_splits(RUNS, held_out, PROTOCOL["n_permutations"],
                                                               PROTOCOL["seed"] + outer):
        key = (held_out, frozenset(train_runs))
        if key not in cache:
            train = reactor.loc[reactor["group_id"].isin(train_runs)]  # master row order, as in ML/18
            out = ep.fit_predict(train, test, FEATURES, "target_pcn", EPICL, joint=False)
            cache[key] = {c: out[c] for c in COLUMNS}
        rows.append(test[["sample_id", "group_id", "time_h"]].assign(
            k=k, permutation=permutation, observed=test["target_pcn"].to_numpy(float), **cache[key]))
    print(f"{held_out}: {len(cache)} fits, {time.time() - start:.0f} s", flush=True)
pred = pd.concat(rows, ignore_index=True)

ref = pd.read_csv(CODE_ROOT / "results/tables/18_epicl_paper_models/reactor_loro_predictions.csv").query(
    "feature_set == 'Full reactor'")[["sample_id", "predicted"]]
j = pred.query("k == 7 and permutation == 0").merge(ref, on="sample_id", suffixes=("", "_ref"), validate="one_to_one")
diff = float((j["predicted"] - j["predicted_ref"]).abs().max())
print(f"k = 7 vs leave one run out (ML/18 C, Full reactor): max abs difference {diff:.2e} (n = {len(j)})")
assert len(j) == len(reactor) and diff < 1e-6
pred.to_csv(RESULTS.tables / "learning_curve_predictions.csv", index=False)
print(f"done in {time.time() - start:.0f} s")


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json", CONFIG_DIR / "epicl.json", CONFIG_DIR / "learning_curve.json"])
