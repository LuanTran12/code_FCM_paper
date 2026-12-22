"""Supplementary Table S2: statistics of all GPR models (held out predictions versus observed qPCR PCN).

Observed values come from the released master tables (flask: `qpcr_pcn` of flask/flask_master.xlsx; reactor:
`qpcr_pcn` of reactor/reactor_master.xlsx, joined to the predictions by sample_id). Predictions are
model results of ML/01 to ML/05 (results/tables/): flask LOCO (01), strain transfer (02), reactor LOO V04 "Full
reactor" (03), reactor without R1 in training (04), reactor feature ablation (05) and grouped permutation importance
(05). No model is trained here and no random numbers are used.

Sample sets (selection rules, not tuned on results):
- Flask V04.1 all constructs: 210 samples (S6 A), all time points, before 6 h, from 6 h (split on time_h).
- Flask V04.1 18.46 kbp: constructs 18460bp and 18460bp_DH5a, 70 samples (Fig 5 A and C for the two windows).
- Strain transfer: Forward (18460bp held out) and Reverse (18460bp_DH5a held out), with the reference LOCO rows of
  the same constructs.
- Reactor: Bioreactor4 with 2 <= time_h <= 14 (R1 to R4: 52 samples; R2 to R4: 39; non induced control R1: 13; r and
  R2 reported as n/a for the control), "Run 1 to 8" = all Bioreactor2 rows with a prediction plus the 52 Bioreactor4
  rows (112), and the model without R1 in training (39 samples).
- S2b: the feature ablation scenarios of ML/05 evaluated on the 52 Bioreactor4 samples (S8).
Statistics: Pearson r, R2 (1 - SS_res / SS_tot), RMSE, MAE and bias in PCN units (residual = predicted - observed),
nominal 95 % coverage = share of observed values within predicted +- 1.96 x predictive SD. Samples of one cultivation
are not independent; the values are descriptive.
"""

# %% 1. Imports, paths and settings
import sys
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import attach_reactor_observations, ResultDirectories, load_flask, load_reactor  # noqa: E402
from t2_metrics import prediction_metrics  # noqa: E402

STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)

TABLES = CODE_ROOT / "results/tables"
INPUTS = {
    "flask_loco": TABLES / "01_flask_gpr_loco/cultivation_holdout_predictions.csv",
    "flask_transfer": TABLES / "02_flask_strain_transfer/S7_transfer_predictions.csv",
    "reactor_loo": TABLES / "03_reactor_gpr_loo/cultivation_holdout_predictions.csv",
    "without_r1": TABLES / "04_reactor_without_control/predictions_without_R1_training.csv",
    "s8_refit": TABLES / "05_reactor_feature_analysis/S8_refit_predictions_all_runs.csv",
    "permutation": TABLES / "05_reactor_feature_analysis/S8_permutation_summary_112.csv",
}
missing = [path for path in INPUTS.values() if not path.exists()]
if missing:
    raise FileNotFoundError("Missing ML outputs: " + ", ".join(str(p) for p in missing) + ". Run ML/run_all.py first.")

COLUMN_ORDER = ["Shown in", "Model", "Samples", "n", "r", "R²", "RMSE", "MAE", "Bias", "95 % coverage"]
S2B_SHOWN = {"Full model": "S8 A", "Without DRAQ5": "S8 B", "Without scatter": "S8 C",
             "DRAQ5 + scatter only": "S8 D"}


# %% 2. Load the masters (observed values) and the model results
flask_master = load_flask()[["sample_id", "qpcr_pcn"]]
reactor = load_reactor()
flask_loco = pd.read_csv(INPUTS["flask_loco"])
flask_transfer = pd.read_csv(INPUTS["flask_transfer"])
reactor_loo = pd.read_csv(INPUTS["reactor_loo"])
without_r1_ml = pd.read_csv(INPUTS["without_r1"])
s8_ml = pd.read_csv(INPUTS["s8_refit"])
permutation = pd.read_csv(INPUTS["permutation"])


# %% 3. Flask rows: master observed values joined to the model predictions by sample_id
def join_flask(predictions, label):
    joined = predictions.rename(columns={"observed": "observed_in_ml_table"}).merge(
        flask_master, on="sample_id", how="left", validate="many_to_one")
    if joined["qpcr_pcn"].isna().any():
        raise RuntimeError(f"{label}: a prediction row has no master qPCR PCN.")
    joined["observed"] = joined["qpcr_pcn"]
    return joined


flask_gpr = join_flask(flask_loco, "flask LOCO")
fig5_gpr = flask_gpr.loc[flask_gpr["construct_id"].isin(["18460bp", "18460bp_DH5a"])]
if len(flask_gpr) != 210 or len(fig5_gpr) != 70:
    raise RuntimeError("Expected 210 flask samples, 70 of them 18.46 kbp samples.")
s7 = join_flask(flask_transfer, "flask transfer")

rows = []
for samples, table in (("All time points", flask_gpr),
                       ("Before 6 h", flask_gpr.loc[flask_gpr.time_h.lt(6)]),
                       ("From 6 h", flask_gpr.loc[flask_gpr.time_h.ge(6)])):
    rows.append({"Shown in": "S6 A", "Model": "Flask V04.1 all constructs", "Samples": samples,
                 **prediction_metrics(table)})
for shown, samples, table in (("table only", "All time points", fig5_gpr),
                              ("Fig 5 A", "Before 6 h", fig5_gpr.loc[fig5_gpr.time_h.lt(6)]),
                              ("Fig 5 C", "From 6 h", fig5_gpr.loc[fig5_gpr.time_h.ge(6)])):
    rows.append({"Shown in": shown, "Model": "Flask V04.1 18.46 kbp", "Samples": samples, **prediction_metrics(table)})
for direction, held_out, shown_transfer, shown_reference in (
    ("Forward", "18460bp", "S7 A", "S7 C"), ("Reverse", "18460bp_DH5a", "S7 B", "S7 C"),
):
    transfer = s7.loc[s7["scenario"].eq(direction)]
    if not transfer["construct_id"].eq(held_out).all():
        raise RuntimeError(f"{direction}: construct differs from the held out construct.")
    rows.append({"Shown in": shown_transfer, "Model": "Flask V04.1 strain transfer", "Samples": direction,
                 **prediction_metrics(transfer)})
    rows.append({"Shown in": shown_reference, "Model": "Flask V04.1 reference LOCO", "Samples": direction,
                 **prediction_metrics(flask_gpr.loc[flask_gpr["construct_id"].eq(held_out)])})


# %% 4. Reactor observations and predictions by sample ID
def join_reactor(predictions):
    joined = attach_reactor_observations(
        predictions.rename(columns={"observed": "observed_in_ml_table"}), reactor, "reactor")
    joined["observed"] = joined["qpcr_pcn"]
    joined["observed_abs_difference_to_ml_table"] = (joined["observed_in_ml_table"] - joined["observed"]).abs()
    return joined


v04 = join_reactor(reactor_loo.loc[reactor_loo["feature_set"].eq("Full reactor")])
br4_52 = v04.loc[v04["experiment"].eq("Bioreactor4") & v04["time_h"].between(2, 14)]
br4_39 = br4_52.loc[~br4_52["reactor"].eq("R1")]
br4_r1 = br4_52.loc[br4_52["reactor"].eq("R1")]
runs_112 = pd.concat([v04.loc[v04["experiment"].eq("Bioreactor2")], br4_52])
without_r1 = join_reactor(without_r1_ml)
s8 = join_reactor(s8_ml)
counts = {"BR4 2-14 h": len(br4_52), "BR4 R2-R4": len(br4_39), "BR4 R1": len(br4_r1),
          "Run 1 to 8": len(runs_112), "BR2 in Run 1 to 8": int(runs_112.experiment.eq("Bioreactor2").sum()),
          "without R1": len(without_r1)}
if counts != {"BR4 2-14 h": 52, "BR4 R2-R4": 39, "BR4 R1": 13, "Run 1 to 8": 112,
              "BR2 in Run 1 to 8": 60, "without R1": 39}:
    raise RuntimeError(f"Unexpected reactor sample counts: {counts}")
if set(without_r1["sample_id"]) != set(br4_39["sample_id"]):
    raise RuntimeError("The without R1 predictions do not cover the 39 Bioreactor4 R2 to R4 samples.")

rows.append({"Shown in": "Fig 6", "Model": "Reactor V04", "Samples": "Bioreactor4 R1 to R4, 2 to 14 h",
             **prediction_metrics(br4_52)})
rows.append({"Shown in": "Fig 6", "Model": "Reactor V04", "Samples": "Bioreactor4 R2 to R4, 2 to 14 h",
             **prediction_metrics(br4_39)})
rows.append({"Shown in": "S8 E", "Model": "Reactor V04 without R1 in training",
             "Samples": "Bioreactor4 R2 to R4, 2 to 14 h", **prediction_metrics(without_r1)})
rows.append({"Shown in": "table only", "Model": "Reactor V04", "Samples": "Run 1 to 8", **prediction_metrics(runs_112)})
control = prediction_metrics(br4_r1)
control.update({"r": "n/a", "R²": "n/a"})
rows.append({"Shown in": "Fig 6", "Model": "Reactor V04",
             "Samples": "Non-induced control, Bioreactor4 R1, 2 to 14 h", **control})
s2a = pd.DataFrame(rows)[COLUMN_ORDER]

sample_audit = pd.concat([
    br4_52.assign(row="Bioreactor4 R1 to R4, 2 to 14 h"),
    br4_39.assign(row="Bioreactor4 R2 to R4, 2 to 14 h"),
    without_r1.assign(row="Reactor V04 without R1 in training"),
    runs_112.assign(row="Run 1 to 8"),
    br4_r1.assign(row="Non-induced control"),
])[["row", "experiment", "run_id", "reactor", "time_h", "sample_id", "observed", "observed_in_ml_table",
    "observed_abs_difference_to_ml_table", "predicted", "prediction_std"]]


# %% 5. S2b: feature ablation scenarios of ML/05 on the 52 Bioreactor4 samples
s8_br4 = s8.loc[s8["experiment"].eq("Bioreactor4") & s8["time_h"].between(2, 14)]
s2b_rows = []
for scenario in pd.unique(s8["scenario"]):
    part = s8_br4.loc[s8_br4["scenario"].eq(scenario)]
    if set(part["sample_id"]) != set(br4_52["sample_id"]):
        raise RuntimeError(f"S8 scenario {scenario}: sample set differs from the 52 Bioreactor4 samples.")
    metrics = prediction_metrics(part)
    s2b_rows.append({"Scenario": scenario, "Shown in": S2B_SHOWN.get(scenario, "table only"),
                     "n": metrics["n"], "r": metrics["r"], "R²": metrics["R²"],
                     "RMSE": metrics["RMSE"], "MAE": metrics["MAE"]})
s2b = pd.DataFrame(s2b_rows)

# Consistency: the full model of ML/05 and the V04 Full reactor model of ML/03 are the same model on 112 samples.
full_check = s8.loc[s8["scenario"].eq("Full model"), ["sample_id", "predicted"]].merge(
    runs_112[["sample_id", "predicted"]], on="sample_id", how="outer", suffixes=("_s8", "_v04"), indicator=True)
full_model_max_difference = float((full_check["predicted_s8"] - full_check["predicted_v04"]).abs().max())
full_model_same_samples = bool(full_check["_merge"].eq("both").all())

# Footnotes: permutation results of ML/05; baseline RMSE from the Run 1 to 8 row.
perm = permutation.set_index("feature_family")
baseline_rmse = float(s2a.loc[s2a.Samples.eq("Run 1 to 8"), "RMSE"].iloc[0])
base_footnote = (
    "Each reactor run was held out once, and the model was trained on the remaining seven runs. "
    "Statistics cover the 52 observations from the Bioreactor case study shown in Figure 6 (R1 to R4, 2 to 14 h)."
)
permutation_footnote = (
    "S8 F shows the grouped permutation importance of the full model on all eight runs "
    f"(n = {len(runs_112)}, {int(perm['n_repeats'].iloc[0])} repeats): RMSE increase "
    f"DRAQ5 {perm.loc['DRAQ5', 'mean_rmse_increase']:.1f} ± {perm.loc['DRAQ5', 'sd_rmse_increase']:.1f}, "
    f"scatter {perm.loc['Scatter', 'mean_rmse_increase']:.1f} ± {perm.loc['Scatter', 'sd_rmse_increase']:.1f}, "
    f"growth rates {perm.loc['Growth rates', 'mean_rmse_increase']:.1f} ± {perm.loc['Growth rates', 'sd_rmse_increase']:.1f}, "
    f"gas/pH {perm.loc['Gas/pH', 'mean_rmse_increase']:.1f} ± {perm.loc['Gas/pH', 'sd_rmse_increase']:.1f} PCN "
    f"(baseline RMSE {baseline_rmse:.1f} PCN)."
)


# %% 6. Export csv and xlsx (sheets S2a and S2b, footnotes under S2b)
s2a.to_csv(RESULTS.tables / "Table_S2a_model_statistics.csv", index=False)
s2b.to_csv(RESULTS.tables / "Table_S2b_reactor_ablation.csv", index=False)
pd.DataFrame([{"footnote_order": 1, "footnote": base_footnote},
              {"footnote_order": 2, "footnote": permutation_footnote}]).to_csv(
    RESULTS.tables / "Table_S2b_footnotes.csv", index=False)
with pd.ExcelWriter(RESULTS.tables / "Table_S2.xlsx", engine="openpyxl") as writer:
    s2a.to_excel(writer, sheet_name="S2a", index=False)
    s2b.to_excel(writer, sheet_name="S2b", index=False)
    sheet_a, sheet_b = writer.book["S2a"], writer.book["S2b"]
    sheet_a.freeze_panes = "A2"
    sheet_b.freeze_panes = "A2"
    footnote_row = len(s2b) + 3
    sheet_b.cell(row=footnote_row, column=1, value=base_footnote)
    sheet_b.merge_cells(start_row=footnote_row, start_column=1, end_row=footnote_row, end_column=7)
    sheet_b.cell(row=footnote_row + 1, column=1, value=permutation_footnote)
    sheet_b.merge_cells(start_row=footnote_row + 1, start_column=1, end_row=footnote_row + 1, end_column=7)
    for sheet in (sheet_a, sheet_b):
        for column_cells in sheet.columns:
            width = min(80, max(len(str(cell.value or "")) for cell in column_cells) + 2)
            sheet.column_dimensions[column_cells[0].column_letter].width = width


# %% 6b. S2e: extraction target GPR (manuscript Table S3), read from the ML/06 held out predictions
S9_SOURCE = CODE_ROOT / "results/tables/06_extraction_target_gpr"
s9_files = {"all": S9_SOURCE / "complete_cultivation_holdout_predictions.csv",
            "flask_panel": S9_SOURCE / "Supplement_S9_panel_A_flask_exact_data.csv",
            "reactor_panel": S9_SOURCE / "Supplement_S9_panel_B_reactor_exact_data.csv"}
if not all(path.exists() for path in s9_files.values()):
    raise FileNotFoundError("Missing ML/06 outputs in " + str(S9_SOURCE) + ". Run ML/run_all.py first.")
s9_all = pd.read_csv(s9_files["all"])
s9_flask_all, s9_reactor_all = s9_all.loc[s9_all["domain"].eq("flask")], s9_all.loc[s9_all["domain"].eq("reactor")]
s9_sets = [
    ("S9 A", "Extraction target GPR, flask", "18.46 kbp, all times", pd.read_csv(s9_files["flask_panel"]), 70),
    ("S9 B", "Extraction target GPR, reactor", "Bioreactor 4, 2 to 14 h with yield", pd.read_csv(s9_files["reactor_panel"]), 40),
    ("table only", "Extraction target GPR, flask", "All 21 cultivations", s9_flask_all, 210),
    ("table only", "Extraction target GPR, reactor", "All eight runs", s9_reactor_all, 110),
]
s2e_rows = []
for shown, model, samples, table, expected_n in s9_sets:
    if len(table) != expected_n:
        raise RuntimeError(f"S2e {samples}: expected {expected_n} samples, found {len(table)}.")
    s2e_rows.append({"Shown in": shown, "Model": model, "Samples": samples, **prediction_metrics(table), "Unit": "Mbp cell^-1"})
s2e = pd.DataFrame(s2e_rows)[COLUMN_ORDER + ["Unit"]]
s2e.to_csv(RESULTS.tables / "Table_S2e_extraction_target_statistics.csv", index=False)
print(s2e.round(4).to_string(index=False))


# %% 7. Report
observed_difference = {"reactor V04 Full reactor": float(v04["observed_abs_difference_to_ml_table"].max()),
                       "without R1": float(without_r1["observed_abs_difference_to_ml_table"].max()),
                       "S8 refit": float(s8["observed_abs_difference_to_ml_table"].max())}
report = f"""Supplementary Table S2 from the released master tables and the ML outputs

Observed values: flask master qpcr_pcn and reactor master qpcr_pcn. Model results read:
{chr(10).join(p.relative_to(CODE_ROOT).as_posix() for p in INPUTS.values())}
Reactor sample counts: {counts}
Max abs difference master qPCR PCN versus the observed column of the ML tables (reactor): {observed_difference}
S8 Full model versus reactor V04 Full reactor predictions on the 112 samples: same samples {full_model_same_samples}, max abs difference {full_model_max_difference:.3g}

S2a:
{s2a.to_string(index=False)}

S2b:
{s2b.to_string(index=False)}

Footnote 1: {base_footnote}
Footnote 2: {permutation_footnote}
Note: the reactor r and R2 of the non induced control row are the text n/a (control row of Fig 6).
No model trained, no random numbers.
"""
print(report)
