"""Reactor GPR V04 trained WITHOUT the non-induced control run R1_Bioreactor4 (sensitivity test, Supplementary S8 E).

Same model, 26 features (Full reactor), seed and 122 observation cohort as 03_reactor_gpr_loo.py. R1_Bioreactor4 is
removed from the training data of every fold; runs R2, R3 and R4 of Bioreactor4 are held out completely, one per fold,
and predicted (39 samples). Prespecified decision rule: Pearson r >= 0.85 and
MAE <= 1.5 * 16.9 PCN, where 16.9 is the MAE of the reference model on the same 39 samples rounded to one decimal
(REFERENCE_MAE, a constant of the rule); the reference metrics shown in performance_comparison.csv are recomputed
here from 03_reactor_gpr_loo.py (Full reactor, same runs).
Requires: 03_reactor_gpr_loo.py has been run (reads its two_panel_figure_data.csv for the reference model).
Outputs: results/{tables}/04_reactor_without_control/.
"""

# %% 1. Prespecified decision rule, frozen settings and paths
from pathlib import Path
import json
import sys

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_reactor
from flowpcn.gpr import grouped_gpr_predictions, regression_metrics
from ML.functions.mlgpr_v04_1 import load_reactor_v04_cohort_from_release, reactor_feature_list

MIN_PEARSON_R = 0.85
MAX_MAE_MULTIPLIER = 1.5
REFERENCE_MAE = 16.9
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
REFERENCE_TABLE = ResultDirectories.for_analysis("03_reactor_gpr_loo").tables / "two_panel_figure_data.csv"
EVALUATION = ["R2_Bioreactor4", "R3_Bioreactor4", "R4_Bioreactor4"]
EXCLUDED_FROM_TRAINING = ("R1_Bioreactor4",)


# %% 2. Data selection: the 122 observation reactor cohort from the released master
data, audit, FEATURES = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
assert FEATURES == reactor_feature_list(CONFIG) and len(FEATURES) == 26


# %% 3. Splitting and fitting: hold out R2 to R4 one at a time, R1 removed from every training fold
predictions, fold_audit = grouped_gpr_predictions(
    data, FEATURES, target="target_pcn", group_column="group_id",
    model_settings=CONFIG["model"], metadata_columns=("sample_id", "time_h"),
    always_excluded_training_groups=EXCLUDED_FROM_TRAINING, evaluation_groups=EVALUATION)
assert len(predictions) == 39 and predictions["group_id"].nunique() == 3


# %% 4. Evaluation against the Full reactor reference model and the prespecified rule
metrics = regression_metrics(predictions)
reference = pd.read_csv(REFERENCE_TABLE)
reference = reference.loc[reference["feature_set"].eq("Full reactor") & reference["group_id"].isin(EVALUATION)].copy()
reference_metrics = regression_metrics(reference)
passes_r = metrics["pearson_r"] >= MIN_PEARSON_R
passes_mae = metrics["mae"] <= MAX_MAE_MULTIPLIER * REFERENCE_MAE
decision = pd.DataFrame([{
    "minimum_pearson_r": MIN_PEARSON_R, "maximum_mae_multiplier": MAX_MAE_MULTIPLIER,
    "reference_mae_constant": REFERENCE_MAE, "maximum_allowed_mae": MAX_MAE_MULTIPLIER * REFERENCE_MAE,
    **metrics, "passes_r": passes_r, "passes_mae": passes_mae,
    "works_without_control": bool(passes_r and passes_mae)}])
comparison = pd.DataFrame([{"model": "Current V04", **reference_metrics},
                           {"model": "R1 excluded from training", **metrics}])
print(comparison.round(3).to_string(index=False))


# %% 5. Export
predictions.to_csv(RESULTS.tables / "predictions_without_R1_training.csv", index=False)
comparison.to_csv(RESULTS.tables / "performance_comparison.csv", index=False)
decision.to_csv(RESULTS.tables / "prespecified_decision_rule.csv", index=False)
report = (f"Prespecified rule: r >= {MIN_PEARSON_R} and MAE <= {MAX_MAE_MULTIPLIER * REFERENCE_MAE:.2f} PCN.\n\n"
          + comparison.to_string(index=False) + "\n\n" + decision.to_string(index=False))
print(report)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json"])
