"""Figure 4: glycerol (panel A) and qPCR derived pDNA versus FCM excess pDNA (panel B), Bioreactor 4.

Data (released): reactor/reactor_master.xlsx via common.release_data.load_reactor(). Campaign: Bioreactor4 (runs R1 to R4).
Panel A: offline glycerol [g L^-1] (column `offline_Glycerol in g/L`), R1 to R4, 0 to 14 h.
Panel B: x = qPCR derived pDNA [Mbp chromosome equivalent^-1] = qpcr_pcn x 18.46 / 1000 (pAV1, 18460 bp);
the x bounds use the same factor on qpcr_sample_sd_only_lower and qpcr_sample_sd_only_upper (+-1 SD bounds, exported
but not drawn). y = FCM excess pDNA [Mbp cell^-1] = Mean_MFI_equivalent_Mbp minus the non induced run R1 at the same
time_h. Rows: R2 to R4 with both values present. The OLS fit (6 to 14 h) and its 95 % prediction interval for an
individual observation are the figure's own regression; no model is trained. No random numbers are used.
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
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_reactor  # noqa: E402
from final_publication import (  # noqa: E402
    apply_publication_config, draw_prediction_interval, figure_size, ordinary_ols_prediction,
    save_figure_triplet,
)
from f4_reactor_br4 import br4_fcm_excess, qpcr_pdna_mbp_per_ce  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)

CAMPAIGN = "Bioreactor4"
PLASMID_SIZE_KBP = 18.46  # pAV1, 18460 bp
# Layout constant only: panel B x limit = 1.08 x the largest x value at an 18.0 kbp plasmid size
LIMIT_SIZE_KBP = 18.0
FIT_START_H = 6
X = "qPCR_derived_pDNA_Mbp_per_CE"
Y = "FCM_excess_pDNA_Mbp_per_cell_4p56"


# %% 2. Load the reactor master and derive the BR4 quantities
reactor = load_reactor()
br4 = br4_fcm_excess(reactor).rename(columns={"experiment": "campaign"})
if not br4["campaign"].eq(CAMPAIGN).all():
    raise RuntimeError("br4_fcm_excess returned rows outside Bioreactor 4.")


# %% 3. Panel A: glycerol, BR4 R1 to R4, 0 to 14 h
glycerol = (
    br4.loc[br4["time_h"].between(0, 14),
            ["campaign", "run_id", "sample_id", "reactor", "time_h", "offline_Glycerol in g/L"]]
    .rename(columns={"offline_Glycerol in g/L": "Glycerol in g/L"})
    .sort_values(["reactor", "time_h"]).reset_index(drop=True)
)
if len(glycerol) != 56 or glycerol["Glycerol in g/L"].isna().any():
    raise RuntimeError(f"Expected 56 complete glycerol rows, found {len(glycerol)}.")


# %% 4. Panel B: qPCR derived pDNA versus FCM excess pDNA, BR4 R2 to R4
selected = br4.loc[br4["reactor"].isin(["R2", "R3", "R4"]) & br4["qpcr_pcn"].notna() & br4[Y].notna()].copy()
association = pd.DataFrame({
    "campaign": selected["campaign"],
    "run_id": selected["run_id"],
    "sample_id": selected["sample_id"],
    "reactor": selected["reactor"],
    "time_h": selected["time_h"],
    "PCN": selected["qpcr_pcn"],
    "plasmid_size_kbp": PLASMID_SIZE_KBP,
    X: qpcr_pdna_mbp_per_ce(selected["qpcr_pcn"], PLASMID_SIZE_KBP),
    "qPCR_pDNA_lower_Mbp_per_CE": qpcr_pdna_mbp_per_ce(selected["qpcr_sample_sd_only_lower"], PLASMID_SIZE_KBP),
    "qPCR_pDNA_upper_Mbp_per_CE": qpcr_pdna_mbp_per_ce(selected["qpcr_sample_sd_only_upper"], PLASMID_SIZE_KBP),
    "DNA_Mbp_per_cell_4p56": selected["DNA_Mbp_per_cell_4p56"],
    "matched_R1_DNA_Mbp_per_cell_4p56": selected["matched_R1_DNA_Mbp_per_cell_4p56"],
    Y: selected[Y],
}).sort_values(["reactor", "time_h"]).reset_index(drop=True)
if len(association) != 39 or association["time_h"].ge(FIT_START_H).sum() != 27:
    raise RuntimeError("Expected 39 pairs, 27 of them from 6 h.")
if association["time_h"].max() > 14:
    raise RuntimeError("Panel B contains rows after 14 h.")


# %% 5. OLS fit for 6 to 14 h and the correlation for 2 to 14 h
fit_data = association.loc[association["time_h"].ge(FIT_START_H)].copy()
model, interval = ordinary_ols_prediction(fit_data, X, Y)
r_fit, p_fit = stats.pearsonr(fit_data[X], fit_data[Y])
r_all, p_all = stats.pearsonr(association[X], association[Y])
statistics = pd.DataFrame([
    {"window": "6 to 14 h", "n": len(fit_data), "pearson_r": r_fit, "pearson_p": p_fit,
     "slope": model.params[1], "intercept": model.params[0], "r2": model.rsquared},
    {"window": "2 to 14 h", "n": len(association), "pearson_r": r_all, "pearson_p": p_all,
     "slope": np.nan, "intercept": np.nan, "r2": np.nan},
])


# %% 6. Plot
colors = {"R1": "#666666", "R2": "#56B4E9", "R3": "#E69F00", "R4": "#D55E5E"}
labels = {
    "R1": "20 g L$^{-1}$, non-induced (background)",
    "R2": "10 g L$^{-1}$", "R3": "20 g L$^{-1}$", "R4": "40 g L$^{-1}$",
}
figure, (axis_a, axis_b) = plt.subplots(
    1, 2, figsize=figure_size(170, 80), gridspec_kw={"width_ratios": [.4, .6]})
figure.subplots_adjust(left=.09, right=.975, bottom=.29, top=.76, wspace=.38)

for run in ("R2", "R3", "R4", "R1"):
    rows = glycerol.loc[glycerol.reactor.eq(run)].sort_values("time_h")
    axis_a.plot(rows.time_h, rows["Glycerol in g/L"], marker="o", markersize=3, linewidth=1,
                linestyle="--" if run == "R1" else "-", color=colors[run], label=labels[run])
axis_a.axvline(6, color=".65", linestyle="--", linewidth=.8)
axis_a.set(xlabel="Cultivation time [h]", ylabel="Glycerol [g L$^{-1}$]", xlim=(0, 14), xticks=range(0, 15, 2))

for run in ("R2", "R3", "R4"):
    rows = association.loc[association.reactor.eq(run)]
    early = rows.time_h.lt(FIT_START_H)
    axis_b.scatter(rows.loc[early, X], rows.loc[early, Y], s=22, facecolors="none",
                   edgecolors=colors[run], linewidth=.9)
    axis_b.scatter(rows.loc[~early, X], rows.loc[~early, Y], s=22, color=colors[run],
                   edgecolor="black", linewidth=.25)
draw_prediction_interval(axis_b, interval, X)
axis_b.axhline(0, color=".65", linewidth=.7)
fit = statistics.loc[statistics.window.eq("6 to 14 h")].iloc[0]
annotation = axis_b.text(.72, .95, f"r = {fit.pearson_r:.3f}\nn = {int(fit.n)}",
                         transform=axis_b.transAxes, ha="left", va="top", fontsize=7)
x_limit = float(qpcr_pdna_mbp_per_ce(association["PCN"], LIMIT_SIZE_KBP).max() * 1.08)
if association[X].max() > x_limit or interval[X].max() > x_limit:
    raise RuntimeError("Points would fall outside the x limit; extend deliberately.")
axis_b.set(xlabel="qPCR derived pDNA, 18.46 kbp plasmid\n[Mbp chromosome equivalent$^{-1}$]",
           ylabel="FCM excess pDNA\n[Mbp cell$^{-1}$]", xlim=(0, x_limit))
axis_b.set_xticks(range(0, int(x_limit) + 1))
for letter, axis in zip("AB", (axis_a, axis_b)):
    axis.text(.01, 1.04, letter, transform=axis.transAxes, fontsize=PUBLICATION["text"]["panel_labelsize"],
              fontweight="bold", ha="left", va="bottom")
figure.legend(*axis_a.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52, .985),
              ncol=4, frameon=False, fontsize=6.6)


# %% 7. Export of the figure and the exact plotted data
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)
glycerol.to_csv(RESULTS.tables / "panel_A.csv", index=False)
association.to_csv(RESULTS.tables / "panel_B.csv", index=False)
interval.to_csv(RESULTS.tables / "panel_B_interval.csv", index=False)
statistics.to_csv(RESULTS.tables / "statistics.csv", index=False)


# %% 8. Report
report = f"""Figure 4 (reactor master of the data release), Bioreactor 4

Panel A: offline glycerol, BR4 R1 to R4, 0 to 14 h, {len(glycerol)} rows.
Panel B: x = qpcr_pcn x {PLASMID_SIZE_KBP} / 1000; bounds from qpcr_sample_sd_only_lower and qpcr_sample_sd_only_upper
with the same factor (exported, not drawn); y = FCM excess pDNA relative to BR4 R1 at the same time.
{len(association)} rows (R2 to R4), {len(fit_data)} from {FIT_START_H} h. The released master has BR4 R1 blank from 24 h
and no process conditions of other runs; the plotted window (0 to 14 h) is not affected.
OLS (6 to 14 h): n {int(fit.n)}, r {fit.pearson_r:.6f}, slope {fit.slope:.6f}, intercept {fit.intercept:.6f}, r2 {fit.r2:.6f}.
Pearson r for 2 to 14 h: {r_all:.6f} (n {len(association)}).
Interval: ordinary 95 % prediction interval of the OLS fit for an individual observation. Samples from the same
reactor run are repeated measurements and not independent; r, p and the interval are descriptive.
No model was trained. No random numbers were used.
"""
print(report)
