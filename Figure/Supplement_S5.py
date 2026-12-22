"""Supplementary S5: Bioreactor 4 cell concentration, FCM excess pDNA, qPCR derived PCN and DNA classes.

Data (released): reactor/reactor_master.xlsx via common.release_data.load_reactor(). Campaign: Bioreactor4 (R1 to R4).
Panel A: cell concentration [events mL^-1] (offline_Cells [events/mL]), R1 to R4, 0 to 14 h (log axis).
Panel B: FCM excess pDNA [Mbp cell^-1] = Mean_MFI_equivalent_Mbp minus BR4 R1 at the same time_h; R2 to R4.
Panel C: qPCR derived PCN (qpcr_pcn), R1 to R4. The exported range is the +-1 SD bound (qpcr_sample_sd_only_lower and
qpcr_sample_sd_only_upper); the figure draws the PCN points only.
Panel D: DNA class fractions (Fraction_CE1, CE2, CE4, CE8), 2 to 14 h. The class boundaries [Mbp, 4.56 Mbp scale] are
converted from the calibration stored in the master (Calibration_bin_edge_*, Calibration_fit_slope and intercept).
No model is trained and no random numbers are used.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_reactor  # noqa: E402
from final_publication import apply_publication_config, figure_size, save_figure_triplet  # noqa: E402
from f4_reactor_br4 import br4_fcm_excess, calibration_boundaries_mbp  # noqa: E402
from plot_annotations import mark_scatter  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)
CAMPAIGN = "Bioreactor4"


# %% 2. Load the reactor master and derive the BR4 quantities
reactor = load_reactor()
br4 = br4_fcm_excess(reactor).rename(columns={"experiment": "campaign"})
if not br4["campaign"].eq(CAMPAIGN).all():
    raise RuntimeError("br4_fcm_excess returned rows outside Bioreactor 4.")
ids = ["campaign", "run_id", "sample_id", "reactor", "time_h"]
window = br4.loc[br4["time_h"].between(0, 14)].sort_values(["reactor", "time_h"])


# %% 3. Panel A: cell concentration
cell5 = window[ids + ["offline_Cells [events/mL]", "offline_Cells_stdv [events/mL]"]].rename(
    columns={"offline_Cells [events/mL]": "Cells [events/mL]",
             "offline_Cells_stdv [events/mL]": "Cells_stdv [events/mL]"}).reset_index(drop=True)
if len(cell5) != 56 or cell5["Cells [events/mL]"].isna().any():
    raise RuntimeError("Expected 56 complete cell concentration rows.")


# %% 4. Panel B: FCM excess pDNA, R2 to R4
fcm5 = window.loc[
    window["reactor"].isin(["R2", "R3", "R4"]) & window["qpcr_pcn"].notna()
    & window["FCM_excess_pDNA_Mbp_per_cell_4p56"].notna(),
    ids + ["DNA_Mbp_per_cell_4p56", "matched_R1_DNA_Mbp_per_cell_4p56", "FCM_excess_pDNA_Mbp_per_cell_4p56"],
].reset_index(drop=True)
if len(fcm5) != 39:
    raise RuntimeError(f"Expected 39 FCM excess rows, found {len(fcm5)}.")


# %% 5. Panel C: qPCR PCN with the +-1 SD range
qpcr5 = pd.DataFrame({
    **{column: window[column] for column in ids},
    "PCN": window["qpcr_pcn"],
    "lower range": window["qpcr_sample_sd_only_lower"],
    "upper range": window["qpcr_sample_sd_only_upper"],
    "sd_only_lower": window["qpcr_sample_sd_only_lower"],
    "sd_only_upper": window["qpcr_sample_sd_only_upper"],
}).reset_index(drop=True)
if len(qpcr5) != 56 or qpcr5["PCN"].isna().any():
    raise RuntimeError("Expected 56 complete qPCR rows.")


# %% 6. Panel D: DNA class fractions and class boundaries from the stored calibration
classes_source = window.loc[window["time_h"].between(2, 14) & window["Fraction_CE1"].notna()]
classes_source = calibration_boundaries_mbp(classes_source)
classes5 = pd.DataFrame({
    **{column: classes_source[column] for column in ids},
    "Bin1_fraction": classes_source["Fraction_CE1"],
    "Bin2_fraction": classes_source["Fraction_CE2"],
    "Bin3_fraction": classes_source["Fraction_CE4"],
    "Bin4_fraction": classes_source["Fraction_CE8"],
    "class_boundary_1C_2C_Mbp_4p56": classes_source["boundary_1C_2C_Mbp"],
    "class_boundary_2C_4C_Mbp_4p56": classes_source["boundary_2C_4C_Mbp"],
    "class_boundary_4C_8C_Mbp_4p56": classes_source["boundary_4C_8C_Mbp"],
}).reset_index(drop=True)
boundary_columns = [c for c in classes5 if c.startswith("class_boundary")]
if len(classes5) != 52 or classes5[boundary_columns].isna().any().any():
    raise RuntimeError("Expected 52 class rows with a stored calibration.")
if classes5[boundary_columns].nunique().max() != 1:
    raise RuntimeError("More than one calibration in the BR4 class rows.")
b1, b2, b3 = classes5[boundary_columns].iloc[0]
class_labels = [f"≤ {b1:.2f} Mbp", f"{b1:.2f}–{b2:.2f} Mbp", f"{b2:.2f}–{b3:.2f} Mbp", f"> {b3:.2f} Mbp"]


# %% 7. Plot
colors = {"R1": "#666666", "R2": "#56B4E9", "R3": "#E69F00", "R4": "#D55E5E"}
labels = {"R1": "20 g L$^{-1}$, non-induced (background)", "R2": "10 g L$^{-1}$",
          "R3": "20 g L$^{-1}$", "R4": "40 g L$^{-1}$"}
class_colors = ["#1D4E89", "#5FA8D3", "#F9A03F", "#D1495B"]


def make_s5(final=True):
    """Draw the four-panel supplementary figure."""
    fig = plt.figure(figsize=figure_size(170, 198))
    grid = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, .90], left=.13, right=.97, bottom=.13, top=.90,
                            hspace=.42, wspace=.40)
    axes = [fig.add_subplot(grid[i, :]) for i in range(3)]
    for run, label in labels.items():
        rows = cell5.loc[cell5.reactor.eq(run)]
        mark_scatter(axes[0].scatter(rows.time_h, rows["Cells [events/mL]"], s=18, color=colors[run],
                                     edgecolor="black", linewidth=.2, label=label))
    for run in ("R2", "R3", "R4"):
        rows = fcm5.loc[fcm5.reactor.eq(run)]
        mark_scatter(axes[1].scatter(rows.time_h, rows.FCM_excess_pDNA_Mbp_per_cell_4p56, s=18,
                                     color=colors[run], edgecolor="black", linewidth=.2))
    for run in labels:
        rows = qpcr5.loc[qpcr5.reactor.eq(run)]
        mark_scatter(axes[2].scatter(rows.time_h, rows.PCN, s=18, color=colors[run],
                                     edgecolor="black", linewidth=.2))
    for index, (axis, ylabel, letter) in enumerate(zip(
        axes,
        ("Cell concentration\n[events mL$^{-1}$]", "FCM excess pDNA\n[Mbp cell$^{-1}$]", "qPCR derived PCN [-]"),
        "ABC",
    )):
        axis.axvline(6, color=".65", linestyle="--", linewidth=.8)
        axis.set_xlim(0, 14)
        axis.set_xticks(range(0, 15, 2))
        axis.set_ylabel(ylabel)
        axis.text(.01, 1.06, letter, transform=axis.transAxes, fontsize=PUBLICATION["text"]["panel_labelsize"],
                  fontweight="bold", ha="right", va="bottom")
        if index < 2:
            axis.tick_params(axis="x", labelbottom=False)
        else:
            axis.set_xlabel("Cultivation time [h]")
    axes[1].spines["bottom"].set_position(("data", 0))
    axes[1].tick_params(axis="x", labelbottom=False)
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=1e7)
    axes[0].yaxis.set_major_locator(FixedLocator([1e7, 1e8, 1e9, 1e10, 1e11]))
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    axes[2].yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .985),
               ncol=4, frameon=False, fontsize=7)
    class_axes = [fig.add_subplot(grid[3, index]) for index in range(4)]
    if final:
        for axis in class_axes:
            position = axis.get_position()
            axis.set_position([position.x0, position.y0, position.width, position.height - .027])
    for index, (axis, run) in enumerate(zip(class_axes, labels)):
        rows = classes5.loc[classes5.reactor.eq(run)].sort_values("time_h")
        axis.stackplot(rows.time_h, *[rows[f"Bin{i}_fraction"] * 100 for i in range(1, 5)], colors=class_colors)
        axis.axvline(6, color=".65", linestyle="--", linewidth=.8)
        axis.set(xlim=(2, 14), ylim=(0, 100), xlabel="Cultivation time [h]")
        axis.set_xticks([2, 6, 10, 14])
        axis.set_title(labels[run], fontsize=7, pad=8)
        if index == 0:
            axis.set_ylabel("Cells [%]")
            axis.text(-.35, 1.04, "D", transform=axis.transAxes, fontsize=PUBLICATION["text"]["panel_labelsize"],
                      fontweight="bold", ha="right", va="bottom")
        else:
            axis.tick_params(labelleft=False)
    handles = [Patch(facecolor=color, label=label) for color, label in zip(class_colors, class_labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .018), ncol=4, frameon=False,
               fontsize=6.5, title="DNA class", title_fontsize=6.5)
    return fig


# %% 8. Export
final_figure = make_s5(True)
save_figure_triplet(final_figure, RESULTS.figures, STEM)
plt.close(final_figure)
exports = {"S5_A_cell_concentration.csv": cell5, "S5_B_FCM_excess_pDNA.csv": fcm5,
           "S5_C_qPCR_PCN.csv": qpcr5, "S5_D_DNA_classes.csv": classes5}
for filename, table in exports.items():
    table.to_csv(RESULTS.tables / filename, index=False)


# %% 9. Report
report = f"""Supplementary S5 (reactor master of the data release), Bioreactor 4

A: offline_Cells [events/mL] and offline_Cells_stdv [events/mL], {len(cell5)} rows (0 to 14 h), SD not drawn.
B: FCM excess pDNA relative to BR4 R1 at the same time, R2 to R4, {len(fcm5)} rows.
C: qpcr_pcn, {len(qpcr5)} rows; exported range = +-1 SD bounds (qpcr_sample_sd_only_lower and upper); not drawn.
D: Fraction_CE1, CE2, CE4, CE8, {len(classes5)} rows (2 to 14 h). Class boundaries from the stored calibration:
   {b1:.12f}, {b2:.12f}, {b3:.12f} Mbp (legend: {', '.join(class_labels)}).
No model was trained. No random numbers were used.
"""
print(report)
