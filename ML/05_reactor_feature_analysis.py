"""Reactor feature analysis (Supplementary S8): ten feature scenarios and grouped permutation importance.

Same model, seed (config key `model`, 42) and 122 observation reactor cohort as 03_reactor_gpr_loo.py.
Scenarios (feature families from the config: DRAQ5 = dna, Scatter = scatter, Growth rates = biomass,
Gas/pH = reactor_process): Full model, without each family, each family only, DRAQ5 + scatter only.
Each run is held out completely. Evaluation rows: all rows of the seven other runs and
R1_Bioreactor4 only from 2 to 14 h (112 evaluation observations; the later R1_Bioreactor4 rows remain training
data in the other folds). The displayed Bioreactor4 subset has 52 samples (2 to 14 h, four runs).
Grouped permutation importance (exploratory): the columns of a feature family are permuted jointly (rows
shuffled together) within each held out run of the 112 evaluation rows, 30 repeats, numpy default_rng seed 42;
importance = increase of the pooled RMSE over the unpermuted baseline.
Requires: 04_reactor_without_control.py has been run (S8 panel E combines its predictions with the Full model).
Outputs: results/{tables}/05_reactor_feature_analysis/.
"""

# %% 1. Imports, frozen settings and paths
from pathlib import Path
import json
import sys

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_reactor
from flowpcn.gpr import prediction_statistics
from ML.functions.reactor_evaluation import grouped_reactor_permutation, refit_reactor_scenarios
from ML.functions.mlgpr_v04_1 import load_reactor_v04_cohort_from_release, reactor_feature_list

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
WITHOUT_R1_TABLE = ResultDirectories.for_analysis("04_reactor_without_control").tables / "predictions_without_R1_training.csv"
PERMUTATION_REPEATS = 30
PERMUTATION_SEED = 42
FAMILIES = {"DRAQ5": CONFIG["dna"], "Scatter": CONFIG["scatter"],
            "Growth rates": CONFIG["biomass"], "Gas/pH": CONFIG["reactor_process"]}
FULL = reactor_feature_list(CONFIG)
SCENARIOS = {
    "Full model": FULL,
    "Without DRAQ5": [x for x in FULL if x not in CONFIG["dna"]],
    "Without scatter": [x for x in FULL if x not in CONFIG["scatter"]],
    "Without growth rates": [x for x in FULL if x not in CONFIG["biomass"]],
    "Without gas/pH": [x for x in FULL if x not in CONFIG["reactor_process"]],
    "DRAQ5 only": CONFIG["dna"],
    "Scatter only": CONFIG["scatter"],
    "Growth rates only": CONFIG["biomass"],
    "Gas/pH only": CONFIG["reactor_process"],
    "DRAQ5 + scatter only": CONFIG["dna"] + CONFIG["scatter"],
}
S8_DISPLAYED = ["Full model", "Without DRAQ5", "Without scatter", "DRAQ5 + scatter only"]   # panels A to D


# %% 2. Data selection: 122 observation reactor cohort from the released master
data, audit, FEATURES = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
assert len(FULL) == 26 and len(data) == 122


# %% 3. Splitting and fitting: ten scenarios, complete run holdout, evaluation mask of 112 rows
predictions, metrics_all, fit_audit = refit_reactor_scenarios(
    data, SCENARIOS, target="target_pcn", group_column="group_id", model_settings=CONFIG["model"],
    metadata_columns=("sample_id", "time_h"))
assert len(predictions) == 112 * len(SCENARIOS)
bioreactor4 = predictions.loc[predictions["group_id"].str.endswith("Bioreactor4")
                              & predictions["time_h"].between(2, 14)].copy()
assert len(bioreactor4) == 52 * len(SCENARIOS)
metrics_bioreactor4 = pd.DataFrame([{"scenario": scenario, **prediction_statistics(rows)}
                                    for scenario, rows in bioreactor4.groupby("scenario", sort=False)])
print(metrics_bioreactor4[["scenario", "n", "pearson_r", "mae"]].round(3).to_string(index=False))


# %% 4. Grouped permutation importance of the Full model on the 112 evaluation observations
perm_baseline, perm_repeats, perm_folds, permutation = grouped_reactor_permutation(
    data, FULL, FAMILIES, target="target_pcn", group_column="group_id",
    model_settings=CONFIG["model"], repeats=PERMUTATION_REPEATS, seed=PERMUTATION_SEED)
print(permutation.round(3).to_string(index=False))


# %% 5. With and without R1 in training (S8 panel E), displayed subsets
with_r1 = bioreactor4.loc[bioreactor4["scenario"].eq("Full model")
                          & ~bioreactor4["group_id"].eq("R1_Bioreactor4")].copy()
without_r1 = pd.read_csv(WITHOUT_R1_TABLE)
with_r1["model"] = "With R1 in training"
without_r1["scenario"] = "Full model"
without_r1["model"] = "Without R1 in training"
control_predictions = pd.concat([with_r1, without_r1], ignore_index=True)
control_metrics = pd.DataFrame([{"model": model, **prediction_statistics(rows)}
                                for model, rows in control_predictions.groupby("model", sort=False)])
s8_displayed = bioreactor4.loc[bioreactor4["scenario"].isin(S8_DISPLAYED)].reset_index(drop=True)
assert len(s8_displayed) == 4 * 52 and len(control_predictions) == 78


# %% 6. Export (file names as used by the figure and table scripts)
tables = {
    "S8_refit_predictions_all_runs.csv": predictions,
    "S8_refit_metrics_all_runs.csv": metrics_all,
    "S8_refit_metrics_Bioreactor4_52.csv": metrics_bioreactor4,
    "S8_permutation_baseline_112.csv": perm_baseline,
    "S8_permutation_repeats_112.csv": perm_repeats,
    "S8_permutation_by_fold_112.csv": perm_folds,
    "S8_permutation_summary_112.csv": permutation,
    "S8_Bioreactor4_predictions.csv": s8_displayed,
    "S8_no_control_predictions.csv": control_predictions,
    "S8_no_control_statistics.csv": control_metrics,
}
for name, table in tables.items():
    table.to_csv(RESULTS.tables / name, index=False)
report = ("All scenarios use complete run holdouts. Evaluation: 112 observations; R1_Bioreactor4 is evaluated only from 2 to 14 h. "
          f"Permutation: {PERMUTATION_REPEATS} repeats, seed {PERMUTATION_SEED}.\n\n"
          "ALL RUN METRICS\n" + metrics_all.to_string(index=False) +
          "\n\nBIOREACTOR4 METRICS\n" + metrics_bioreactor4.to_string(index=False) +
          "\n\nPERMUTATION\n" + permutation.to_string(index=False))


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json"])
