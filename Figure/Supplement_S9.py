"""Supplementary S9: model with the extraction target (extracted plasmid DNA per cell) for the 18.46 kbp plasmid (A, flask)
and Bioreactor 4 (B, reactor).

Usage: python Figure/Supplement_S9.py [--model gpr|epicl]   (default gpr; see functions/model_choice.py). EpICL: the same
samples with the predictions of ML/18_epicl_paper_models.py (yield_target_predictions.csv; same target, features and
held-out groups as ML/06); EpICL draws its own (asymmetric) 95 % interval instead of predicted +- 1.96 SD.

Data: held out predictions of ML/06_extraction_target_gpr.py (results/tables/06_extraction_target_gpr/):
Supplement_S9_panel_A_flask_exact_data.csv (70 samples of the constructs 18460bp and 18460bp_DH5a, 7 cultivations),
Supplement_S9_panel_B_reactor_exact_data.csv (40 samples of Bioreactor 4, runs R1 to R4, 2 to 14 h with a yield value) and
complete_cultivation_holdout_predictions.csv (all held out samples). The reactor panel has 40 instead of 52 samples
because the extraction yield was not measured at 2, 3 and 4 h (the list is exported). The target is
OD specific yield x OD600 / FCM cell concentration, in Mbp cell^-1, and is partly circular (FCM cell concentration in the
denominator). Vertical light grey lines: model based 95 % prediction interval, predicted +- 1.96 x predictive SD of the GPR.
Each cultivation (flask) or run (reactor) is held out completely. No model is trained, no random numbers are used, no value
is clipped. The statistics of the table (Table S2e) are produced by Figure/Table_S2.py.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_reactor  # noqa: E402
from final_publication import apply_publication_config, save_figure_triplet  # noqa: E402
from s9_extraction_target import plot_s9_extraction_target  # noqa: E402
from t2_metrics import prediction_metrics  # noqa: E402
from model_choice import LABELS, output_stem, selected_model, source  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
MODEL = selected_model()
LABEL = LABELS[MODEL]
STEM = output_stem(Path(__file__).stem, MODEL)
RESULTS = ResultDirectories.for_analysis(STEM)
SOURCE = CODE_ROOT / "results/tables/06_extraction_target_gpr"
FLASK_PANEL, REACTOR_PANEL = SOURCE / "Supplement_S9_panel_A_flask_exact_data.csv", SOURCE / "Supplement_S9_panel_B_reactor_exact_data.csv"
ALL_PREDICTIONS = SOURCE / "complete_cultivation_holdout_predictions.csv"
missing = [p for p in (FLASK_PANEL, REACTOR_PANEL, ALL_PREDICTIONS) if not p.exists()]
if missing:
    raise FileNotFoundError("Missing ML/06 outputs: " + ", ".join(str(p) for p in missing) + ". Run ML/run_all.py first.")


# %% 2. Checks of the saved predictions
flask, reactor = pd.read_csv(FLASK_PANEL), pd.read_csv(REACTOR_PANEL)
all_predictions = pd.read_csv(ALL_PREDICTIONS)
checks = [
    {"check": "panel A has 70 rows from 7 cultivations", "pass": len(flask) == 70 and flask["group_id"].nunique() == 7},
    {"check": "panel B has 40 rows from 4 runs", "pass": len(reactor) == 40 and reactor["group_id"].nunique() == 4},
    {"check": "sample IDs unique", "pass": not (flask["sample_id"].duplicated().any() or reactor["sample_id"].duplicated().any())},
]
for panel, table in (("A", flask), ("B", reactor)):
    joined = table.merge(all_predictions[["sample_id", "domain", "observed", "predicted", "prediction_std"]],
                         on=["sample_id", "domain"], suffixes=("_panel", "_all"), validate="one_to_one")
    for column in ("observed", "predicted", "prediction_std"):
        difference = float((joined[f"{column}_panel"] - joined[f"{column}_all"]).abs().max())
        checks.append({"check": f"panel {panel} {column} equals the complete predictions", "pass": difference <= 1e-12,
                       "detail": f"max abs difference {difference:.3g}"})

if MODEL == "epicl":  # same samples, EpICL predictions of ML/18 replace the GPR columns of ML/06
    epicl = pd.read_csv(source(MODEL, "yield")).query("model == 'EpICL'").rename(
        columns={"observed": "observed_ml18", "lower_95": "prediction_95_low", "upper_95": "prediction_95_high"})
    model_columns = ["predicted", "prediction_std", "prediction_95_low", "prediction_95_high"]

    def with_epicl(table):
        joined = table.drop(columns=model_columns).merge(
            epicl[["sample_id", "domain", "observed_ml18", *model_columns]], on=["sample_id", "domain"], how="left",
            validate="one_to_one")
        return joined, float((joined["observed"] - joined["observed_ml18"]).abs().max())

    for panel in ("A", "B"):
        original = flask if panel == "A" else reactor
        table, difference = with_epicl(original)
        checks.append({"check": f"panel {panel} EpICL prediction for every sample, same observed target as ML/06",
                       "pass": bool(table["predicted"].notna().all() and difference <= 1e-9),
                       "detail": f"max abs difference of the observed target {difference:.3g}"})
        table = table[list(original.columns)]
        if panel == "A":
            flask = table
        else:
            reactor = table

# Reactor time points without an extraction yield (Bioreactor 4)
reactor_master = load_reactor()
no_yield = reactor_master.loc[reactor_master["experiment"].eq("Bioreactor4")
                              & pd.to_numeric(reactor_master["offline_Yield_OD600 [ug/OD]"], errors="coerce").isna(),
                              ["sample_id", "run_id", "time_h"]].sort_values(["run_id", "time_h"])
no_yield.to_csv(RESULTS.tables / "S9_reactor_missing_yield_timepoints.csv", index=False)
window = no_yield.loc[no_yield["time_h"].between(2, 14)]
checks.append({"check": "Bioreactor 4 has no yield at 2, 3 and 4 h of every run (2 to 14 h window)",
               "pass": set(zip(window["run_id"], window["time_h"])) == {(f"R{i}_Bioreactor4", h) for i in range(1, 5) for h in (2, 3, 4)}})


# %% 3. Statistics of the displayed sets (same definitions as Table S2: r, R2, RMSE, MAE, bias, coverage)
statistics = pd.DataFrame([
    {"shown_in": "S9 A", **prediction_metrics(flask)},
    {"shown_in": "S9 B", **prediction_metrics(reactor)},
]).rename(columns={"R²": "R2", "Bias": "bias", "95 % coverage": "coverage"})
statistics.to_csv(RESULTS.tables / "S9_displayed_statistics.csv", index=False)
stats_a, stats_b = statistics.set_index("shown_in").loc["S9 A"], statistics.set_index("shown_in").loc["S9 B"]
for label, row, r_expected, mae_expected in (("A", stats_a, 0.9182, 1.3380), ("B", stats_b, 0.8223, 0.5128)):
    if MODEL != "gpr":
        break  # the reported values are those of the GPR
    checks.append({"check": f"panel {label} r and MAE reproduce the reported values ({r_expected}, {mae_expected})",
                   "pass": abs(row["r"] - r_expected) <= 1e-4 and abs(row["MAE"] - mae_expected) <= 1e-4,
                   "detail": f"r {row['r']:.6f}, MAE {row['MAE']:.6f}"})
checks = pd.DataFrame(checks)
checks.to_csv(RESULTS.tables / "S9_checks.csv", index=False)
if not checks["pass"].all():
    raise RuntimeError("An S9 check failed:\n" + checks.loc[~checks["pass"]].to_string(index=False))


# %% 4. Plot, check the layout and save
figure, axes, legends, limits = plot_s9_extraction_target(flask, reactor, statistics, PUBLICATION, model_label=LABEL)
figure.canvas.draw()
renderer = figure.canvas.get_renderer()
layout = []
for panel, axis, legend, table in zip(("A", "B"), axes, legends, (flask, reactor)):
    y_low, y_high = axis.get_ylim()
    x_low, x_high = axis.get_xlim()
    layout += [
        {"check": f"panel {panel} legend outside the axes", "pass": not legend.get_window_extent(renderer).overlaps(axis.get_window_extent(renderer))},
        {"check": f"panel {panel} intervals inside the axes", "pass": bool(table["prediction_95_low"].ge(y_low).all() and table["prediction_95_high"].le(y_high).all())},
        {"check": f"panel {panel} equal x and y limits", "pass": bool(np.allclose([x_low, x_high], [y_low, y_high]))},
    ]
layout = pd.DataFrame(layout)
layout.to_csv(RESULTS.tables / "S9_layout_checks.csv", index=False)
if not layout["pass"].all():
    raise RuntimeError("S9 layout check failed:\n" + layout.loc[~layout["pass"]].to_string(index=False))
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)


# %% 5. Export exact plotted data and axis limits
pd.concat([flask.assign(panel="A"), reactor.assign(panel="B")], ignore_index=True).to_csv(RESULTS.tables / "S9_exact_plotted_data.csv", index=False)
pd.DataFrame([{"panel": panel, "x_min": low, "x_max": high, "y_min": low, "y_max": high} for panel, (low, high) in limits.items()]
             ).to_csv(RESULTS.tables / "S9_axis_limits.csv", index=False)
print(statistics.round(4).to_string(index=False))
print(f"Layout checks: {len(layout)}, failures: {int((~layout['pass']).sum())}. No model trained, no random numbers.")
