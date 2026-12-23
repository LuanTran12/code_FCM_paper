"""Supplementary S8: feature analysis of the reactor model (Bioreactor 4, runs R1 to R4, 2 to 14 h, n = 52).

Usage: python Figure/Supplement_S8.py [--model gpr|epicl]   (default gpr; see functions/model_choice.py). EpICL:
the same file names written by ML/18_epicl_paper_models.py (same scenarios, held-out runs and permutations).

Data (released): reactor/reactor_master.xlsx via common.release_data.load_reactor() (observed qPCR PCN `qpcr_pcn`,
joined to the model results by sample_id) and the model results of ML/05_reactor_feature_analysis.py
(results/tables/05_reactor_feature_analysis/): S8_Bioreactor4_predictions.csv (panels A to D: full model, without
DRAQ5, without scatter, DRAQ5 and scatter only; each model trained on all other runs, one run held out),
S8_no_control_predictions.csv and S8_no_control_statistics.csv (panel E: runs R2 to R4 with and without the non
induced run R1 in the training set) and S8_permutation_summary_112.csv (panel F: grouped permutation importance of
the full model on all eight runs, 112 samples; bars = mean increase of the RMSE [PCN] over 30 permutation repeats,
error bars = SD over these repeats, random generator numpy default_rng(42) in ML/05).
Displayed statistics of A to D (r, MAE, n) are recomputed here from the plotted predictions. No model is trained here
and no random numbers are used.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import attach_reactor_observations, CONFIG, ResultDirectories, load_reactor  # noqa: E402
from final_publication import apply_publication_config, figure_size, save_figure_triplet  # noqa: E402
from plot_annotations import mark_scatter, statistics_text  # noqa: E402
from model_choice import LABELS, output_stem, selected_model, source  # noqa: E402

PUB = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUB)
MODEL = selected_model()
LABEL = LABELS[MODEL]
STEM = output_stem(Path(__file__).stem, MODEL)
RESULTS = ResultDirectories.for_analysis(STEM)

CAMPAIGN = "Bioreactor4"
ML05 = source(MODEL, "s8_folder")
FILES = {
    "predictions": ML05 / "S8_Bioreactor4_predictions.csv",
    "metrics": ML05 / "S8_refit_metrics_Bioreactor4_52.csv",
    "no_control_predictions": ML05 / "S8_no_control_predictions.csv",
    "no_control_metrics": ML05 / "S8_no_control_statistics.csv",
    "permutation": ML05 / "S8_permutation_summary_112.csv",
}
missing = [path for path in FILES.values() if not path.exists()]
if missing:
    raise FileNotFoundError("Missing ML outputs: " + ", ".join(str(p) for p in missing) + ". Run ML/run_all.py first.")

COLORS = {"R1_Bioreactor4": "#666666", "R2_Bioreactor4": "#56B4E9", "R3_Bioreactor4": "#E69F00", "R4_Bioreactor4": "#D55E5E"}
LABELS = {
    "R1_Bioreactor4": r"20 g L$^{-1}$, non-induced (background)",
    "R2_Bioreactor4": r"10 g L$^{-1}$",
    "R3_Bioreactor4": r"20 g L$^{-1}$",
    "R4_Bioreactor4": r"40 g L$^{-1}$",
}
GROUPS = list(LABELS)
SCENARIOS = ["Full model", "Without DRAQ5", "Without scatter", "DRAQ5 + scatter only"]


# %% 2. Load the reactor master (observed values) and the model results
reactor = load_reactor()
reactor = reactor.loc[reactor["experiment"].eq(CAMPAIGN)]
model_results = {name: pd.read_csv(path) for name, path in FILES.items()}


def attach_master_observed(table):
    """Use the master qPCR measurement for each predicted sample."""
    order = list(table.columns)
    joined = attach_reactor_observations(table.rename(columns={"observed": "observed_in_ml_table"}), reactor)
    joined["observed"] = joined["qpcr_pcn"]
    difference = float((joined["observed"] - joined["observed_in_ml_table"]).abs().max())
    return joined[order + ["experiment"]], difference


predictions, observed_difference_a_to_d = attach_master_observed(model_results["predictions"])
no_control_predictions, observed_difference_e = attach_master_observed(model_results["no_control_predictions"])
metrics = model_results["metrics"]
no_control_metrics = model_results["no_control_metrics"]
plot_permutation = model_results["permutation"].sort_values("mean_rmse_increase", ascending=False).reset_index(drop=True)
plot_permutation.insert(0, "display_order", np.arange(1, len(plot_permutation) + 1))
plot_permutation["sample_set"] = "All eight reactor runs"
plot_permutation["n_samples"] = 112


# %% 3. Panels A to D (scenarios, Bioreactor 4), E (with and without R1) and F (permutation importance)
fig, axes = plt.subplots(2, 3, figsize=figure_size(170, 124))
fig.subplots_adjust(left=.09, right=.98, bottom=.12, top=.83, wspace=.46, hspace=.52)

global_lower = min(-80, predictions["predicted"].min() * 1.05)
upper = max(predictions["observed"].max(), predictions["predicted"].max()) * 1.04
xupper = predictions["observed"].max() * 1.04
displayed_rows = []
for axis, scenario, letter in zip(axes.flat[:4], SCENARIOS, "ABCD"):
    block = predictions.loc[predictions["scenario"].eq(scenario)]
    for group in GROUPS:
        rows = block.loc[block["group_id"].eq(group)]
        mark_scatter(axis.scatter(rows["observed"], rows["predicted"], s=15, color=COLORS[group],
                                  edgecolor="black", linewidth=.2, label=LABELS[group], zorder=3))
    identity = axis.plot([0, xupper], [0, xupper], "--", color=".55", linewidth=.75)[0]
    identity.set_gid("identity_line")
    axis.axhline(0, color=".75", linewidth=.55)
    axis.set(xlim=(0, xupper), ylim=(global_lower, upper))
    metric = metrics.loc[metrics["scenario"].eq(scenario)].iloc[0]
    calculated_r = stats.pearsonr(block["observed"], block["predicted"]).statistic
    calculated_mae = np.mean(np.abs(block["predicted"] - block["observed"]))
    displayed_rows.append({"panel": letter, "scenario": scenario, "n": len(block),
                           "pearson_r": calculated_r, "mae": calculated_mae,
                           "ml_pearson_r": metric["pearson_r"], "ml_mae": metric["mae"], "ml_n": int(metric["n"])})
    statistics_text(axis, .96, .04, f"{scenario}\nr = {calculated_r:.3f}, n = {len(block)}\nMAE = {calculated_mae:.1f}",
                    ha="right", va="bottom", fontsize=6.3,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .84, "pad": .7})
    axis.text(-.15, 1.03, letter, transform=axis.transAxes, fontsize=PUB["text"]["panel_labelsize"],
              fontweight="bold", va="bottom")
    axis.set_xlabel("Observed qPCR derived PCN [-]", fontsize=7)
    axis.set_ylabel(f"{LABEL} predicted PCN [-]", fontsize=7, labelpad=4)
    axis.tick_params(axis="both", labelsize=7)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))

axis = axes[1, 1]
control_colors = {"With R1 in training": "#0072B2", "Without R1 in training": "#D55E5E"}
c_upper = max(no_control_predictions["observed"].max(), no_control_predictions["predicted"].max()) * 1.08 * 1.28
c_lower = min(-20, no_control_predictions["predicted"].min() * 1.1)
identity = axis.plot([0, c_upper], [0, c_upper], "--", color=".55", linewidth=.75)[0]
identity.set_gid("identity_line")
for model_name, rows in no_control_predictions.groupby("model", sort=False):
    mark_scatter(axis.scatter(
        rows["observed"], rows["predicted"], s=15,
        facecolors=control_colors[model_name] if model_name.startswith("With ") else "none",
        edgecolors=control_colors[model_name], linewidth=.75, label=model_name, zorder=3))
    ml_row = no_control_metrics.loc[no_control_metrics["model"].eq(model_name)].iloc[0]
    displayed_rows.append({"panel": "E", "scenario": model_name, "n": len(rows),
                           "pearson_r": stats.pearsonr(rows["observed"], rows["predicted"]).statistic,
                           "mae": float(np.mean(np.abs(rows["predicted"] - rows["observed"]))),
                           "ml_pearson_r": ml_row["pearson_r"], "ml_mae": ml_row["mae"], "ml_n": int(ml_row["n"])})
axis.set(xlim=(0, c_upper), ylim=(c_lower, c_upper))
axis.set_xlabel("Observed qPCR derived PCN [-]", fontsize=7)
axis.set_ylabel(f"{LABEL} predicted PCN [-]", fontsize=7, labelpad=4)
axis.tick_params(axis="both", labelsize=7)
lines = ["R2 to R4"]
for row in no_control_metrics.itertuples(index=False):
    short = "With R1" if row.model.startswith("With ") else "Without R1"
    lines.extend([f"{short}: r = {row.pearson_r:.3f}, n = {int(row.n)}", f"MAE = {row.mae:.1f}"])
statistics_text(axis, .96, .04, "\n".join(lines), ha="right", va="bottom", fontsize=5.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .84, "pad": .7})
axis.legend(loc="upper left", frameon=False, fontsize=5.8)
axis.text(.01, 1.03, "E", transform=axis.transAxes, fontsize=PUB["text"]["panel_labelsize"],
          fontweight="bold", va="bottom")

axis = axes[1, 2]
y_positions = np.arange(len(plot_permutation))
axis.barh(y_positions, plot_permutation["mean_rmse_increase"], xerr=plot_permutation["sd_rmse_increase"],
          color=".52", edgecolor=".25", linewidth=.45,
          error_kw={"ecolor": ".20", "elinewidth": .75, "capsize": 2, "capthick": .75})
axis.set_yticks(y_positions, plot_permutation["feature_family"], fontsize=7)
axis.invert_yaxis()
axis.set_xlabel("RMSE increase [PCN]", fontsize=7)
axis.tick_params(axis="x", labelsize=7)
axis.set_xlim(0, float((plot_permutation["mean_rmse_increase"] + plot_permutation["sd_rmse_increase"]).max() * 1.08))
axis.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="upper"))
axis.text(.01, 1.03, "F", transform=axis.transAxes, fontsize=PUB["text"]["panel_labelsize"],
          fontweight="bold", va="bottom")

condition_handles = [Line2D([], [], marker="o", linestyle="none", markersize=4, markerfacecolor=COLORS[group],
                            markeredgecolor="black", markeredgewidth=.25, label=LABELS[group]) for group in GROUPS]
fig.legend(handles=condition_handles, loc="upper center", bbox_to_anchor=(.53, .985), ncol=4,
           frameon=False, fontsize=6.3, columnspacing=.8, handletextpad=.35)


# %% 4. Save
save_figure_triplet(fig, RESULTS.figures, STEM)
plt.close(fig)


# %% 5. Export exact plotted data and displayed statistics
exports = {
    "S8_Bioreactor4_predictions.csv": predictions,
    "S8_refit_metrics_Bioreactor4_52.csv": metrics,
    "S8_no_control_predictions.csv": no_control_predictions,
    "S8_no_control_statistics.csv": no_control_metrics,
    "S8_F_grouped_permutation_importance.csv": plot_permutation,
}
for filename, table in exports.items():
    table.to_csv(RESULTS.tables / filename, index=False)
displayed_statistics = pd.DataFrame(displayed_rows)
displayed_statistics.to_csv(RESULTS.tables / "S8_displayed_statistics.csv", index=False)


# %% 6. Report
report = f"""Supplementary S8 from the released reactor master and the ML/05 results

Observed PCN: qpcr_pcn of reactor/reactor_master.xlsx (Bioreactor 4), joined on sample_id.
Max abs difference master PCN versus the observed column of the ML tables: {observed_difference_a_to_d:.3g} (A to D), {observed_difference_e:.3g} (E).
Model results read: {', '.join(p.relative_to(CODE_ROOT).as_posix() for p in FILES.values())}
Displayed statistics recomputed from the plotted data, with the metrics table of ML/05 for comparison:
{displayed_statistics.to_string(index=False)}
Permutation importance (panel F, baseline RMSE {plot_permutation['baseline_rmse'].iloc[0]:.1f} PCN, {int(plot_permutation['n_repeats'].iloc[0])} repeats):
{plot_permutation[['feature_family', 'mean_rmse_increase', 'sd_rmse_increase']].to_string(index=False)}
No model trained here, no random numbers.
"""
print(report)
