"""Figure 3: qPCR derived pDNA, FCM excess pDNA and extracted pDNA per cell (flask cultivations from 6 h).

Data (released): flask/flask_master.xlsx via common.release_data.load_flask().
Cohort: 210 plasmid bearing samples with qPCR and all 22 model feature columns (21 cultivations),
restricted to time_h >= 6 h (105 samples). Plotted quantities, all columns of the master or formulas of them:
  qPCR derived pDNA [Mbp chromosome equivalent^-1] = qpcr_pcn x plasmid size [bp] / 1e6
  FCM excess pDNA [Mbp cell^-1]                    = FCM_excess_pDNA_Mbp_per_cell
  Extracted pDNA [Mbp cell^-1]                     = extracted_pDNA_Mbp_per_cell
The three OLS lines and the ordinary 95 % prediction intervals for an individual observation are the
figure's own regressions (statsmodels OLS, no model is trained). No random numbers are used.
Display ranges: y -5 to 32 Mbp on every panel; x 0 to 19.5 for qPCR derived
pDNA (panels A and C); x 0 to 32 for extracted pDNA (panel B, identity line to 32). The script stops if any
point or prediction interval falls outside these ranges.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_flask  # noqa: E402
from final_publication import (  # noqa: E402
    apply_publication_config, draw_prediction_interval, figure_size, ordinary_ols_prediction,
    save_figure_triplet,
)
from f3_flask_cohort import (  # noqa: E402
    CONSTRUCT_COLORS, CONSTRUCT_LABELS, CONSTRUCT_ORDER, flask_background,
    model_feature_columns, prepare_flask_figure_cohort, qpcr_pdna_mbp_per_ce,
)

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
MODEL_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
STEM = Path(__file__).stem
FROM_HOUR = 6
COMMON_Y_LIMITS = (-5, 32)       # Mbp, all panels
QPCR_X_LIMITS = (0, 19.5)        # Mbp chromosome equivalent^-1, panels A and C
EXTRACTED_X_LIMITS = (0, 32)     # Mbp cell^-1, panel B
PANEL_B_X_TICKS = [0, 8, 16, 24, 32]


# %% 2. Load the flask master and select the cohort (from 6 h)
flask = load_flask()
cohort = prepare_flask_figure_cohort(flask, model_feature_columns(MODEL_CONFIG))
data = cohort.loc[cohort["time_h"].ge(FROM_HOUR)].copy()

# FCM background from the control rows (audit columns; the plotted FCM excess is the master column)
background = flask_background(flask)
data = data.merge(background, on="time_h", how="left", validate="many_to_one")
data["total_DNA_Mbp_per_cell_figure_pipeline"] = pd.to_numeric(data["total_DNA_Mbp_per_cell_figure_pipeline"], errors="coerce")
data["fcm_excess_recomputed_Mbp_per_cell"] = data["total_DNA_Mbp_per_cell_figure_pipeline"] - data["background_Mbp"]
data["qpcr_pdna_mbp_per_ce_kbp_formula"] = qpcr_pdna_mbp_per_ce(data["qpcr_pcn"], data["plasmid_size_kbp"])

required = ["construct_id", "group_id", "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
            "extracted_pDNA_Mbp_per_cell", "offline_Yield_OD600_ug_per_OD_ml"]
if len(data) != 105 or data["group_id"].nunique() != 21:
    raise RuntimeError("Figure 3 requires 105 observations from 21 cultivations.")
if data[required].isna().any().any():
    raise RuntimeError("Figure 3 contains missing required values.")


# %% 3. Fit the three displayed OLS relationships
relationships = [
    ("A", "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
     "qPCR derived pDNA\n[Mbp chromosome equivalent$^{-1}$]", "FCM excess pDNA [Mbp cell$^{-1}$]"),
    ("B", "extracted_pDNA_Mbp_per_cell", "FCM_excess_pDNA_Mbp_per_cell",
     "Extracted pDNA [Mbp cell$^{-1}$]", "FCM excess pDNA [Mbp cell$^{-1}$]"),
    ("C", "qpcr_pdna_mbp_per_ce", "extracted_pDNA_Mbp_per_cell",
     "qPCR derived pDNA\n[Mbp chromosome equivalent$^{-1}$]", "Extracted pDNA [Mbp cell$^{-1}$]"),
]
predictions, statistics_rows = {}, []
for letter, x_name, y_name, _, _ in relationships:
    model, prediction = ordinary_ols_prediction(data, x_name, y_name)
    pearson = stats.pearsonr(data[x_name], data[y_name])
    predictions[letter] = prediction
    statistics_rows.append({
        "panel": letter, "x": x_name, "y": y_name, "n": len(data),
        "n_cultivations": data["group_id"].nunique(),
        "pearson_r": pearson.statistic, "pearson_p": pearson.pvalue,
        "ols_intercept": model.params[0], "ols_slope": model.params[1], "ols_r2": model.rsquared,
        "interval_displayed": "ordinary 95% prediction interval for an individual observation",
    })
    prediction.assign(panel=letter).to_csv(
        RESULTS.tables / f"Figure3_panel_{letter}_OLS_prediction_interval.csv", index=False)
statistics_table = pd.DataFrame(statistics_rows)
statistics_table.to_csv(RESULTS.tables / "Figure3_statistics.csv", index=False)

plotted_columns = [
    "sample_id", "group_id", "construct_id", "biological_replicate", "time_h",
    "plasmid_size_bp", "plasmid_size_kbp", "qpcr_pcn", "qpcr_lower", "qpcr_upper",
    "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
    "total_DNA_Mbp_per_cell_figure_pipeline", "background_Mbp", "background_sd_Mbp",
    "background_n", "fcm_excess_recomputed_Mbp_per_cell", "offline_Yield_OD600_ug_per_OD_ml",
    "offline_OD600", "offline_Cells_events_per_ml",
    "extracted_pDNA_ug_per_ml", "extracted_pDNA_ug_per_cell", "extracted_pDNA_Mbp_per_cell",
]
data[plotted_columns].to_csv(RESULTS.tables / "Figure3_exact_plotted_data.csv", index=False)

# Check that the fixed display ranges do not clip any point or prediction interval
for letter, x_name, y_name, _, _ in relationships:
    x_limits = EXTRACTED_X_LIMITS if letter == "B" else QPCR_X_LIMITS
    y_values = pd.concat([data[y_name], predictions[letter]["prediction_interval_lower"],
                          predictions[letter]["prediction_interval_upper"]])
    if (data[x_name].min() < x_limits[0] or data[x_name].max() > x_limits[1]
            or y_values.min() < COMMON_Y_LIMITS[0] or y_values.max() > COMMON_Y_LIMITS[1]):
        raise RuntimeError(f"Panel {letter}: a point or prediction interval lies outside the fixed ranges.")


# %% 4. Render Figure 3
figure, axes = plt.subplots(1, 3, figsize=figure_size(170, 82))
figure.subplots_adjust(left=.105, right=.97, bottom=.27, top=.68, wspace=.52)
statistics_artists = []
for axis, (letter, x_name, y_name, xlabel, ylabel) in zip(axes, relationships):
    for construct in CONSTRUCT_ORDER:
        rows = data.loc[data["construct_id"].eq(construct)]
        axis.scatter(rows[x_name], rows[y_name], s=18,
                     marker="s" if construct == "18460bp_DH5a" else "o",
                     color=CONSTRUCT_COLORS[construct], edgecolor="black", linewidth=.3,
                     alpha=.82, zorder=3)
    draw_prediction_interval(axis, predictions[letter], x_name)
    if letter == "B":
        identity_max = EXTRACTED_X_LIMITS[1]
        axis.plot([0, identity_max], [0, identity_max], "--", color="0.55", linewidth=.8, zorder=2)
    row = statistics_table.loc[statistics_table["panel"].eq(letter)].iloc[0]
    statistics_artists.append(axis.text(
        .04, .96, f"r = {row.pearson_r:.3f}, n = {int(row.n)}", transform=axis.transAxes,
        ha="left", va="top", fontsize=7))
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.axhline(0, color=".65", linewidth=.7, zorder=0)
    axis.set_ylim(*COMMON_Y_LIMITS)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="lower"))
    if letter == "B":
        axis.set_xlim(*EXTRACTED_X_LIMITS)
        axis.set_xticks(PANEL_B_X_TICKS)
    else:
        axis.set_xlim(*QPCR_X_LIMITS)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="upper"))
    axis.text(-.04, 1.08, letter, transform=axis.transAxes,
              fontsize=PUBLICATION["text"]["panel_labelsize"], fontweight="bold", ha="left", va="bottom")

construct_handles = [
    Line2D([], [], marker="s" if construct == "18460bp_DH5a" else "o", linestyle="none",
           markerfacecolor=CONSTRUCT_COLORS[construct], markeredgecolor="black",
           markeredgewidth=.3, markersize=4.3, label=CONSTRUCT_LABELS[construct])
    for construct in CONSTRUCT_ORDER
]
method_handles = [
    Line2D([], [], color="black", linewidth=1.1, label="OLS fit"),
    Patch(facecolor="black", alpha=.10, edgecolor="none", label="95% prediction interval"),
    Line2D([], [], color="0.55", linestyle="--", linewidth=.8, label="Identity (Panel B)"),
]
figure.legend(handles=construct_handles + method_handles, loc="upper center",
              bbox_to_anchor=(.53, .985), ncol=5, frameon=False, fontsize=6.5,
              handletextpad=.35, columnspacing=.75)


# %% 5. Export
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)


# %% 6. Report
fcm_difference = float((data.fcm_excess_recomputed_Mbp_per_cell - data.FCM_excess_pDNA_Mbp_per_cell).abs().max())
formula_difference = float((data.qpcr_pdna_mbp_per_ce - data.qpcr_pdna_mbp_per_ce_kbp_formula).abs().max())
report = f"""Figure 3 (flask master of the data release)

Cohort: {len(cohort)} plasmid bearing samples with qPCR and complete model features, from {cohort.group_id.nunique()} cultivations;
plotted: time_h >= {FROM_HOUR} h, {len(data)} samples from {data.group_id.nunique()} cultivations.
FCM background recomputed from the control rows, max abs difference to the master column
FCM_excess_pDNA_Mbp_per_cell: {fcm_difference:.3e} Mbp cell^-1.
qPCR derived pDNA, bp / 1e6 versus kbp / 1000 formula, max abs difference: {formula_difference:.3e}.
Statistics:
{statistics_table[['panel', 'n', 'n_cultivations', 'pearson_r', 'pearson_p', 'ols_slope', 'ols_intercept', 'ols_r2']].to_string(index=False)}
Intervals: ordinary 95 % prediction interval of the OLS fit for an individual observation. Observations
from the same cultivation are not independent, so the interval and the p values are descriptive only.
No model was trained. No random numbers were used.
"""
print(report)
