"""Supplementary S7: strain transfer of the flask model between the BL21-derived strain and DH5alpha (18.46 kbp).

Usage: python Figure/Supplement_S7.py [--model gpr|epicl]   (default gpr; see functions/model_choice.py). EpICL:
ML/18_epicl_paper_models.py (flask_strain_transfer_predictions.csv; reference = EpICL leave one cultivation out).

Data (released): flask/flask_master.xlsx via common.release_data.load_flask() (observed qPCR PCN) and
the model results of ML/02_flask_strain_transfer.py (results/tables/02_flask_strain_transfer/
S7_transfer_predictions.csv: Forward = 18460bp held out, trained with 18460bp_DH5a; Reverse = 18460bp_DH5a held out,
trained with 18460bp), joined by sample_id. The reference bars ("Reference LOCO") use the held out predictions of
ML/01_flask_gpr_loco.py (results/tables/01_flask_gpr_loco/cultivation_holdout_predictions.csv) for the same
constructs. Panels A and B: transfer predictions with their 95 % prediction interval (predicted +- 1.96 x predictive
SD, vertical bars); open symbols before 6 h, filled from 6 h. Panels C and D: Pearson r and MAE [PCN] of the transfer
model and of the reference LOCO model. Observations of one cultivation are not independent, so r and MAE are
descriptive. No model is trained and no random numbers are used.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_flask  # noqa: E402
from final_publication import apply_publication_config, save_figure_triplet  # noqa: E402
from s7_transfer import plot_strain_transfer_final, summarise  # noqa: E402
from model_choice import LABELS, output_stem, selected_model, source, with_interval  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
MODEL = selected_model()
LABEL = LABELS[MODEL]
STEM = output_stem(Path(__file__).stem, MODEL)
RESULTS = ResultDirectories.for_analysis(STEM)

TRANSFER_PREDICTIONS = source(MODEL, "strain_transfer")
LOCO_PREDICTIONS = source(MODEL, "flask_loco")
DIRECTIONS = (("Forward", "18460bp"), ("Reverse", "18460bp_DH5a"))  # (scenario, held out construct)
MODEL_COLUMNS = ["predicted", "prediction_std", "lower_95", "upper_95"]


# %% 2. Load the master (observed values) and the model results
flask = load_flask()
observed_master = flask[["sample_id", "qpcr_pcn"]]
transfer = with_interval(pd.read_csv(TRANSFER_PREDICTIONS))
loco = with_interval(pd.read_csv(LOCO_PREDICTIONS))


# %% 3. Join the transfer predictions to the master rows by sample_id
s7 = transfer[["scenario", "group_id", "sample_id", "construct_id", "time_h", "observed", *MODEL_COLUMNS]].merge(
    observed_master, on="sample_id", how="left", validate="many_to_one")
if s7["qpcr_pcn"].isna().any():
    raise RuntimeError("A transfer prediction has no master qPCR PCN.")
observed_difference = float((s7["observed"] - s7["qpcr_pcn"]).abs().max())
s7["observed"] = s7["qpcr_pcn"]
s7["time_window"] = np.where(s7["time_h"].astype(float).lt(6), "before 6 h", "from 6 h")
s7 = s7[["scenario", "group_id", "sample_id", "construct_id", "time_h", "time_window", "observed", *MODEL_COLUMNS]]
for direction, held_out in DIRECTIONS:
    if not s7.loc[s7["scenario"].eq(direction), "construct_id"].eq(held_out).all():
        raise RuntimeError(f"{direction}: construct differs from the held out construct.")
reference = loco.loc[loco["construct_id"].isin([held for _, held in DIRECTIONS])].merge(
    observed_master, on="sample_id", how="left", validate="one_to_one")
reference["observed"] = reference["qpcr_pcn"]


# %% 4. Metrics shown in panels A to D
metric_rows = []
for direction, held_out in DIRECTIONS:
    transfer_rows = s7.loc[s7["scenario"].eq(direction)]
    reference_rows = reference.loc[reference["construct_id"].eq(held_out)]
    for model_name, table in (("Transfer", transfer_rows), ("Reference LOCO", reference_rows)):
        metric_rows.append({
            "direction": direction, "model": model_name, "n": len(table),
            "pearson_r": stats.pearsonr(table.observed, table.predicted).statistic,
            "mae": float(np.mean(np.abs(table.predicted - table.observed))),
        })
plot_metrics = pd.DataFrame(metric_rows)
transfer_summary = summarise(s7, by=("scenario",)).rename(columns={"scenario": "direction"})


# %% 5. Plot, layout of the panel letters and the legend of panel D
figure = plot_strain_transfer_final(s7, plot_metrics, PUBLICATION["text"]["panel_labelsize"])
for axis in figure.axes[:2]:
    axis.set_xlabel("Observed qPCR derived PCN [-]")
    axis.set_ylabel(f"{LABEL} predicted qPCR derived PCN [-]")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="lower"))
    for label in axis.texts:
        if label.get_text().startswith("r ="):
            label.set_position((.10, .94))
for axis in figure.axes:
    for label in list(axis.texts):
        if label.get_text() in tuple("ABCD"):
            label.remove()
for letter, axis in zip("ABCD", figure.axes):
    axis.text(.01, .98, letter, transform=axis.transAxes, fontsize=PUBLICATION["text"]["panel_labelsize"],
              fontweight="bold", ha="left", va="top")
figure.subplots_adjust(left=.15, right=.96, bottom=.12, top=.91, wspace=.46, hspace=.52)
# The legend of panel D must sit above all bars: extend the MAE axis (still starting at 0) to 1.35 times the highest
# bar. No value is changed.
axis_d = figure.axes[3]
if axis_d.get_ylabel() != "MAE [PCN]":
    raise RuntimeError("Panel D is not the MAE panel.")
axis_d.set_ylim(0, max(patch.get_height() for patch in axis_d.patches) * 1.35)


# %% 6. Save
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)


# %% 7. Export exact plotted data and metrics
s7.to_csv(RESULTS.tables / "S7_exact_plotted_data.csv", index=False)
plot_metrics.to_csv(RESULTS.tables / "S7_plot_metrics.csv", index=False)
transfer_summary.to_csv(RESULTS.tables / "S7_transfer_metrics.csv", index=False)


# %% 8. Report
report = f"""Supplementary S7 (strain transfer, {LABEL}) from the released flask master and the model results

Inputs: flask/flask_master.xlsx; {TRANSFER_PREDICTIONS.relative_to(CODE_ROOT).as_posix()}; {LOCO_PREDICTIONS.relative_to(CODE_ROOT).as_posix()}
Forward holds out 18460bp (n = {int(s7.scenario.eq('Forward').sum())}); Reverse holds out 18460bp_DH5a (n = {int(s7.scenario.eq('Reverse').sum())}).
Max abs difference master qPCR PCN versus the observed column of the ML transfer table: {observed_difference:.3g}
Displayed metrics:
{plot_metrics.to_string(index=False)}
Transfer summary:
{transfer_summary.to_string(index=False)}
No model trained, no random numbers.
"""
print(report)
