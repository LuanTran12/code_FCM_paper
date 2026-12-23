"""Extraction target GPR (Supplementary S9): extracted plasmid DNA per cell instead of the qPCR PCN.

Same GPR as ML/01 and ML/03 (constant * RBF + white noise kernel, median imputation, standardisation, normalised
target; settings in config/gpr.json key `model`, seed 42, 10 restarts) with the same fixed predictors:
23 flask features (scatter, dna, biomass, flask_context) and 26 reactor features (scatter, dna, biomass, reactor_process).
Only the response variable changes.
Target (both systems): extracted plasmid DNA in Mbp cell^-1 = OD specific yield [ug OD^-1 mL^-1] x OD600 / cell
concentration [events mL^-1] / (1e6 bp x 650 Da bp^-1 x 1.66054e-24 g Da^-1 in ug). The cell concentration is FCM
derived, so the target is partly circular with respect to the FCM input measurements. No transformation, no clipping.
Data: released masters only (flask/flask_master.xlsx, reactor/reactor_master.xlsx through common.release_data).
Cohorts: flask, plasmid bearing samples with a yield value and complete features (210, 21 cultivations); reactor, all
rows with a yield value and complete features (110, 8 runs; no yield at 2, 3 and 4 h of the Bioreactor 4 runs). The
growth rates of the first sample of a reactor run are 0, as in ML/03. Nothing is removed from the training data.
Grouped cross-validation holds out each complete cultivation (flask) or run (reactor) once. Preprocessing and kernel
fitting use only the training data in each fold. Interval: predicted +- 1.96 x predictive SD of the GPR (model
based, not an empirically calibrated confidence interval).
Outputs: results/{tables,models}/06_extraction_target_gpr/.
"""

# %% 1. Imports, frozen settings and paths
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask, load_reactor
from flowpcn.cohorts import flask_feature_list, reactor_feature_list
from flowpcn.gpr import build_gpr, fit_gpr, predict_gpr, prediction_summary
from flowpcn.metrics import Z95_ROUNDED, gaussian_interval

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
FLASK_FEATURES, REACTOR_FEATURES = flask_feature_list(CONFIG), reactor_feature_list(CONFIG)
assert len(FLASK_FEATURES) == 23 and len(REACTOR_FEATURES) == 26
# mass of 1 Mbp double stranded DNA in ug: 1e6 bp x 650 Da x 1.66054e-24 g Da^-1 x 1e6 ug g^-1
MBP_UG = 1e6 * 650 * 1.66054e-24 * 1e6
print("model settings:", CONFIG["model"], f"| 1 Mbp = {MBP_UG:.7g} ug")


# %% 2. Target and inclusion: flask (210 samples, 21 cultivations)
flask = load_flask().copy()
flask["group_id"] = flask["run_id"].astype(str)
flask["yield_od_ug_per_od_ml"] = pd.to_numeric(flask["offline_Yield_OD600_ug_per_OD_ml"], errors="coerce")
flask["offline_od600_for_target"] = pd.to_numeric(flask["offline_OD600"], errors="coerce")
flask["cell_concentration_for_target"] = pd.to_numeric(flask["offline_Cells_events_per_ml"], errors="coerce")
flask["extracted_ug_per_ml"] = flask["yield_od_ug_per_od_ml"] * flask["offline_od600_for_target"]
flask["extracted_ug_per_cell"] = flask["extracted_ug_per_ml"] / flask["cell_concentration_for_target"]
flask["target_yield"] = flask["extracted_ug_per_cell"] / MBP_UG
flask["plasmid_size_kbp"] = pd.to_numeric(flask["plasmid_size_bp"], errors="coerce") / 1000
for feature in FLASK_FEATURES:
    flask[feature] = pd.to_numeric(flask[feature], errors="coerce")
flask_audit = flask[["sample_id", "run_id", "sample_type", "yield_od_ug_per_od_ml", "offline_od600_for_target",
                     "cell_concentration_for_target", "extracted_ug_per_ml", "extracted_ug_per_cell", "target_yield"]].copy()
flask_audit["plasmid_bearing"] = flask["sample_type"].eq("plasmid-bearing")
flask_audit["target_present"] = np.isfinite(flask["target_yield"])
flask_audit["features_complete"] = np.isfinite(flask[FLASK_FEATURES]).all(axis=1)
flask_audit["included"] = flask_audit["plasmid_bearing"] & flask_audit["target_present"] & flask_audit["features_complete"]
flask = flask.loc[flask_audit["included"]].copy()
assert len(flask) == 210 and flask["group_id"].nunique() == 21, "Expected 210 flask observations from 21 cultivations"


# %% 3. Target and inclusion: reactor (110 samples, 8 runs)
reactor = load_reactor().copy()
reactor["group_id"] = reactor["run_id"].astype(str)
reactor["yield_od_ug_per_od_ml"] = pd.to_numeric(reactor["offline_Yield_OD600 [ug/OD]"], errors="coerce")
reactor["offline_od600_for_target"] = pd.to_numeric(reactor["offline_OD600"], errors="coerce")
reactor["cell_concentration_for_target"] = pd.to_numeric(reactor["offline_Cells [events/mL]"], errors="coerce")
reactor["extracted_ug_per_ml"] = reactor["yield_od_ug_per_od_ml"] * reactor["offline_od600_for_target"]
reactor["extracted_ug_per_cell"] = reactor["extracted_ug_per_ml"] / reactor["cell_concentration_for_target"]
reactor["target_yield"] = reactor["extracted_ug_per_cell"] / MBP_UG
for feature in REACTOR_FEATURES:
    reactor[feature] = pd.to_numeric(reactor[feature], errors="coerce")
first_in_run = reactor["time_h"].eq(reactor.groupby("group_id")["time_h"].transform("min"))
for feature in CONFIG["biomass"]:                       # growth rates of the first sample of a run are 0
    reactor.loc[first_in_run & reactor[feature].isna(), feature] = 0.0
reactor_audit = reactor[["sample_id", "run_id", "experiment", "time_h", "yield_od_ug_per_od_ml", "offline_od600_for_target",
                         "cell_concentration_for_target", "extracted_ug_per_ml", "extracted_ug_per_cell", "target_yield"]].copy()
reactor_audit["target_present"] = np.isfinite(reactor["target_yield"])
reactor_audit["features_complete"] = np.isfinite(reactor[REACTOR_FEATURES]).all(axis=1)
reactor_audit["included"] = reactor_audit["target_present"] & reactor_audit["features_complete"]
reactor = reactor.loc[reactor_audit["included"]].copy()
assert len(reactor) == 110 and reactor["group_id"].nunique() == 8, "Expected 110 reactor observations from 8 runs"
assert not (flask["sample_id"].duplicated().any() or reactor["sample_id"].duplicated().any())
assert np.isfinite(flask[["target_yield", *FLASK_FEATURES]]).all(axis=None)
assert np.isfinite(reactor[["target_yield", *REACTOR_FEATURES]]).all(axis=None)
r1_after_14h = reactor.loc[reactor["group_id"].eq("R1_Bioreactor4") & reactor["time_h"].gt(14)]
print(f"cohorts: flask {len(flask)} ({flask['group_id'].nunique()} cultivations), reactor {len(reactor)} "
      f"({reactor['group_id'].nunique()} runs); reactor samples of the noninduced Bioreactor 4 R1 after 14 h: {len(r1_after_14h)}")

TRACE = ["yield_od_ug_per_od_ml", "offline_od600_for_target", "cell_concentration_for_target", "extracted_ug_per_ml",
         "extracted_ug_per_cell", "target_yield"]
flask_audit.to_csv(RESULTS.tables / "flask_inclusion_audit.csv", index=False)
reactor_audit.to_csv(RESULTS.tables / "reactor_inclusion_audit.csv", index=False)
flask[["sample_id", "group_id", "construct_id", "strain", "time_h", *TRACE, *FLASK_FEATURES]].to_csv(
    RESULTS.tables / "flask_model_cohort.csv", index=False)
reactor[["sample_id", "group_id", "experiment", "reactor", "time_h", *TRACE, *REACTOR_FEATURES]].to_csv(
    RESULTS.tables / "reactor_model_cohort.csv", index=False)
pd.DataFrame({"feature": FLASK_FEATURES}).to_csv(RESULTS.tables / "flask_feature_list.csv", index=False)
pd.DataFrame({"feature": REACTOR_FEATURES}).to_csv(RESULTS.tables / "reactor_feature_list.csv", index=False)


# %% 4. Splitting and fitting: complete cultivation (flask) and complete run (reactor) holdout
def holdout(data, features, domain):
    prediction_rows, fit_rows = [], []
    for held_out in sorted(data["group_id"].unique()):
        train, test = data.loc[data["group_id"].ne(held_out)], data.loc[data["group_id"].eq(held_out)]
        assert set(train["group_id"]).isdisjoint(test["group_id"])
        model = build_gpr(CONFIG["model"])
        fit = fit_gpr(model, train[features], train["target_yield"])
        predicted, prediction_std = predict_gpr(model, test[features])
        metadata = ["sample_id", "group_id", "time_h"] + [c for c in ("construct_id", "strain", "experiment", "reactor") if c in test]
        output = test[metadata].copy()
        output["domain"] = domain
        output["observed"] = test["target_yield"].to_numpy(float)
        output["predicted"], output["prediction_std"] = predicted, prediction_std
        output["prediction_95_low"], output["prediction_95_high"] = gaussian_interval(predicted, prediction_std, Z95_ROUNDED)
        prediction_rows.append(output)
        fit_rows.append({"domain": domain, "held_out_group": held_out, "n_train": len(train), "n_test": len(test), **fit})
        print(f"{domain}: held out {held_out}, n={len(test)}", flush=True)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    assert len(predictions) == len(data) and predictions["sample_id"].is_unique
    return predictions, pd.DataFrame(fit_rows)


flask_predictions, flask_fits = holdout(flask, FLASK_FEATURES, "flask")
reactor_predictions, reactor_fits = holdout(reactor, REACTOR_FEATURES, "reactor")
predictions = pd.concat([flask_predictions, reactor_predictions], ignore_index=True)


# %% 5. Evaluation: all held out samples and the displayed sets (flask 18.46 kbp, Bioreactor 4 2 to 14 h)
flask_display = flask_predictions.loc[flask_predictions["construct_id"].isin(["18460bp", "18460bp_DH5a"])].copy()
flask_display["strain_group"] = np.where(flask_display["construct_id"].eq("18460bp_DH5a"), "DH5alpha", "BL21-derived")
assert len(flask_display) == 70 and flask_display["group_id"].nunique() == 7
reactor_display = reactor_predictions.loc[reactor_predictions["experiment"].eq("Bioreactor4")
                                          & reactor_predictions["time_h"].between(2, 14)].copy()
assert len(reactor_display) == 40 and reactor_display["group_id"].nunique() == 4
rows = []
for domain, scope, frame in (("flask", "all_21_cultivations", flask_predictions), ("flask", "Figure5_18.46_kbp", flask_display),
                             ("reactor", "all_8_runs", reactor_predictions),
                             ("reactor", "Bioreactor4_2_to_14h_with_yield", reactor_display)):
    row = {"domain": domain, "scope": scope, **prediction_summary(frame)}
    row["normalized_rmse_by_observed_sd"] = row["rmse"] / float(frame["observed"].std(ddof=1))
    row["normalized_mae_by_observed_mean"] = row["mae"] / float(frame["observed"].mean())
    rows.append(row)
metrics = pd.DataFrame(rows)
per_group = pd.DataFrame([{"domain": domain, "group_id": group, **prediction_summary(part)}
                          for domain, frame in (("flask", flask_predictions), ("reactor", reactor_predictions))
                          for group, part in frame.groupby("group_id")])
print(metrics.round(4).to_string(index=False))


# %% 6. Export
predictions.to_csv(RESULTS.tables / "complete_cultivation_holdout_predictions.csv", index=False)
flask_display.to_csv(RESULTS.tables / "Supplement_S9_panel_A_flask_exact_data.csv", index=False)
reactor_display.to_csv(RESULTS.tables / "Supplement_S9_panel_B_reactor_exact_data.csv", index=False)
metrics.to_csv(RESULTS.tables / "performance_summary.csv", index=False)
per_group.to_csv(RESULTS.tables / "performance_by_cultivation.csv", index=False)
pd.concat([flask_fits, reactor_fits], ignore_index=True).to_csv(RESULTS.models / "fit_records.csv", index=False)
pd.DataFrame([{"reactor_cohort_n": len(reactor), "reactor_R1_Bioreactor4_after_14h_in_training_data": len(r1_after_14h),
               "reactor_R1_Bioreactor4_after_14h_times_h": ";".join(str(t) for t in sorted(r1_after_14h["time_h"]))}]
             ).to_csv(RESULTS.tables / "reactor_R1_Bioreactor4_after_14h.csv", index=False)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("flask", "flask_master.xlsx"), release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json"])
