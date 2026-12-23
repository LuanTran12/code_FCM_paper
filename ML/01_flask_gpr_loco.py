"""Flask GPR V04.1: leave one complete cultivation out (LOCO). Feeds Figures 2, 3, 5, S2, S3, S4, S6 and Table S2.

Model: Gaussian process regression (constant * RBF + white noise kernel, median imputation, standardisation,
normalised target) with the 23 frozen predictors of config/gpr.json (keys scatter, dna, biomass,
flask_context) and the frozen model settings (key `model`, random seed 42, 10 optimiser restarts).
Data: released flask master only (flask/flask_master.xlsx, through common.release_data).
Cohort: 210 plasmid bearing samples of 21 cultivations (nominal times 1 to 10 h). Target: qpcr_pcn (PCN).
Grouped cross-validation holds out each complete cultivation (run_id) once. Preprocessing and kernel fitting
use only the training cultivations in each fold.
Outputs: results/{tables,models}/01_flask_gpr_loco/.
"""

# %% 1. Imports, frozen settings and paths
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask
from flowpcn.metrics import metrics_by_time_window
from flowpcn.gpr import grouped_gpr_predictions
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
META = ("sample_id", "time_h", "construct_id", "time_window")   # metadata carried into the prediction table
print("model settings:", CONFIG["model"])


# %% 2. Data selection: 210 sample V04.1 cohort from the released flask master
flask_master = load_flask()                                                   # 260 rows, sheet `data`
data, audit, FEATURES = load_flask_v04_1_cohort(flask_master, CONFIG)         # growth rates recomputed (backward log ratio)
assert len(FEATURES) == 23
n_excluded = int((~audit["included"]).sum())
print(f"cohort: {len(data)} samples, {data['group_id'].nunique()} cultivations, {len(FEATURES)} features; "
      f"{n_excluded} master rows excluded (controls without plasmid or without positive qPCR PCN)")
data.to_csv(RESULTS.tables / "flask_V04_1_cohort.csv", index=False)
audit.loc[~audit["included"]].to_csv(RESULTS.tables / "cohort_exclusions.csv", index=False)  # reason per row
pd.DataFrame({"position": range(len(FEATURES)), "feature": FEATURES}).to_csv(
    RESULTS.tables / "features.csv", index=False)


# %% 3. Splitting and fitting: leave one complete cultivation out (21 folds, fresh GPR per fold)
loco, loco_audit = grouped_gpr_predictions(
    data, FEATURES, target="target_pcn", group_column="group_id",
    model_settings=CONFIG["model"], metadata_columns=META)
assert len(loco) == 210 and loco["sample_id"].is_unique and loco["group_id"].nunique() == 21
assert (loco["group_id"] == loco["held_out_group"]).all()


# %% 4. Evaluation: statistics for all samples, by time window and for the 18.46 kbp constructs
window_metrics = metrics_by_time_window  # rows: model, window, n, r, MAE, RMSE, bias

big = loco["construct_id"].isin(["18460bp", "18460bp_DH5a"])
statistics = pd.DataFrame(window_metrics(loco, "LOCO all constructs")
                          + window_metrics(loco.loc[big], "LOCO 18.46 kbp (Fig 5)"))
print(statistics.round(3).to_string(index=False))


# %% 5. Export
loco.to_csv(RESULTS.tables / "cultivation_holdout_predictions.csv", index=False)
statistics.to_csv(RESULTS.tables / "loco_statistics.csv", index=False)
report = f"""Flask GPR V04.1, leave one cultivation out
Input: flask/flask_master.xlsx (released). Cohort: {len(data)} samples, {data['group_id'].nunique()} cultivations,
{len(FEATURES)} features (config gpr.json). Model seed {CONFIG['model']['seed']}, optimiser restarts {CONFIG['model']['optimizer_restarts']}.
{statistics.round(4).to_string(index=False)}
"""
print(report)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("flask", "flask_master.xlsx")], configs=[CONFIG_DIR / "gpr.json"])
