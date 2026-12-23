"""Reactor GPR V04: leave one complete run out, four feature sets. Feeds Figure 6, Supplementary S8 and Table S2.

Model: same GPR as the flask model (constant * RBF + white noise, median imputation, standardisation, normalised
target; settings in config/gpr.json key `model`, seed 42).
Data: released reactor master only (reactor/reactor_master.xlsx through common.release_data). Cohort: 122
observations with a positive qPCR PCN and complete features from eight runs (Bioreactor2 and Bioreactor4, R1 to R4).
Target: qpcr_pcn. The same complete case cohort is used for every feature set.
Feature sets (config keys): DNA only (dna); DNA + scatter (scatter, dna); DNA + scatter + growth rates
(scatter, dna, biomass); Full reactor (scatter, dna, biomass, reactor_process; 26 features).
Time and induction status are not features. Grouped cross-validation holds out each complete run once.
Preprocessing and kernel fitting use only the training runs in each fold.
Outputs: results/{tables,models}/03_reactor_gpr_loo/.
"""

# %% 1. Imports, frozen settings and paths
from pathlib import Path
import json
import sys

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_reactor
from flowpcn.gpr import build_gpr, fit_gpr, predict_gpr, prediction_summary
from ML.functions.mlgpr_v04_1 import load_reactor_v04_cohort_from_release

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
SCATTER, DNA, BIOMASS, PROCESS = (CONFIG[k] for k in ("scatter", "dna", "biomass", "reactor_process"))
FEATURE_SETS = {
    "DNA only": DNA,
    "DNA + scatter": SCATTER + DNA,
    "DNA + scatter + growth rates": SCATTER + DNA + BIOMASS,
    "Full reactor": SCATTER + DNA + BIOMASS + PROCESS,
}
assert len(FEATURE_SETS["Full reactor"]) == 26
assert not {"offline_OD600", "offline_Cells_events_per_ml"} & set(FEATURE_SETS["Full reactor"])


# %% 2. Data selection: 122 observation reactor cohort from the released master
reactor_master = load_reactor()                                               # 159 rows, sheet `data`
data, audit, FEATURES = load_reactor_v04_cohort_from_release(reactor_master, CONFIG)
print(f"cohort: {len(data)} observations, {data['group_id'].nunique()} runs; "
      f"{int((~audit['included']).sum())} master rows excluded")
data.to_csv(RESULTS.tables / "model_cohort.csv", index=False)
audit.loc[~audit["included"]].to_csv(RESULTS.tables / "cohort_exclusions.csv", index=False)  # reason per row
pd.DataFrame([{"feature_set": label, "position": i, "feature": f}
              for label, fs in FEATURE_SETS.items() for i, f in enumerate(fs)]
             ).to_csv(RESULTS.tables / "features.csv", index=False)


# %% 3. Splitting and fitting: complete run holdout (8 folds) for each feature set
fold_predictions, fold_audit = [], []
for label, features in FEATURE_SETS.items():
    for held_out in sorted(data["group_id"].unique()):
        train = data.loc[data["group_id"].ne(held_out)]
        test = data.loc[data["group_id"].eq(held_out)]
        assert set(train["group_id"]).isdisjoint(test["group_id"])
        model = build_gpr(CONFIG["model"])
        fitting = fit_gpr(model, train[features], train["target_pcn"])
        prediction, prediction_std = predict_gpr(model, test[features])
        fold = test[["sample_id", "group_id", "time_h"]].copy()
        fold["feature_set"] = label
        fold["observed"], fold["predicted"], fold["prediction_std"] = test["target_pcn"], prediction, prediction_std
        fold_predictions.append(fold)
        fold_audit.append(dict(feature_set=label, test_group=held_out,
                               train_groups=sorted(train["group_id"].unique()),
                               train_ids=train["sample_id"].tolist(), test_ids=test["sample_id"].tolist(), **fitting))
        print(f"{label}: held out {held_out}, n={len(test)}", flush=True)
predictions = pd.concat(fold_predictions, ignore_index=True)
assert predictions.groupby("feature_set")["sample_id"].nunique().eq(len(data)).all()
assert not predictions.duplicated(["feature_set", "sample_id"]).any()


# %% 4. Evaluation: all eight runs and the displayed Bioreactor4 subset (2 to 14 h) reported separately
figure_data = predictions.loc[predictions["group_id"].str.endswith("Bioreactor4")
                              & predictions["time_h"].between(2, 14)].copy()
assert figure_data.groupby("feature_set").size().eq(52).all()
assert figure_data.groupby(["feature_set", "group_id"]).size().eq(13).all()
metrics, per_run = [], []
for scope, cohort in [("all_8_runs", predictions), ("Bioreactor4_2_to_14h", figure_data)]:
    for label, rows in cohort.groupby("feature_set", sort=False):
        metrics.append(dict(scope=scope, feature_set=label, **prediction_summary(rows)))
        for group, part in rows.groupby("group_id"):
            per_run.append(dict(scope=scope, feature_set=label, group_id=group, **prediction_summary(part)))
metrics = pd.DataFrame(metrics)
print(metrics[["scope", "feature_set", "n", "pearson_r", "mae", "rmse"]].round(3).to_string(index=False))


# %% 5. Export
predictions.to_csv(RESULTS.tables / "cultivation_holdout_predictions.csv", index=False)
figure_data.to_csv(RESULTS.tables / "two_panel_figure_data.csv", index=False)
metrics.to_csv(RESULTS.tables / "overall_metrics.csv", index=False)
pd.DataFrame(per_run).to_csv(RESULTS.tables / "per_cultivation_metrics.csv", index=False)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json"])
