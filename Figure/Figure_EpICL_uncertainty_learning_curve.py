"""EpICL: the epistemic part of the uncertainty shrinks with more training data, the aleatoric part does not.

Data: flask, ML/16_flask_uncertainty_split.py (learning_curve_predictions.csv, EpICL rows; 23 features; each of the 21
cultivations held out, trained on k of the other 20, 5 random orders per held-out cultivation, k = 1 to 20) and reactor,
ML/19_epicl_reactor_learning_curve.py (26 features as Fig 6; each of the 8 runs held out, trained on k of the other 7,
10 random orders, k = 1 to 7). k = 20 and k = 7 are the leave-one-out models of the paper.
Per held-out cultivation or run, training-set size k and random order: root-mean-square over the held-out samples of
the epistemic SD (blue), the aleatoric SD (orange) and the prediction error (RMSE, grey dashed) (functions/
learning_curves.py; the GPR counterpart is Figure_GPR_vs_EpICL_learning_curve). Lines = median over held-out groups and
random orders, bands = interquartile range (robust to the few cultivations with very wide intervals). EpICL's
predictive variance is the sum of the two parts (sigma^2 = sigma_e^2 + sigma_a^2); the epistemic share in the panel
titles is sigma_e^2 / sigma^2 per held-out group (median).
Outputs: results/{figures,tables}/Figure_EpICL_uncertainty_learning_curve/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))
from common.release_data import CONFIG, ResultDirectories  # noqa: E402
from final_publication import apply_publication_config, figure_size, save_figure_triplet  # noqa: E402
from learning_curves import curve, load_learning_curves  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)
EPI, ALE, ERR, INK, INK_2 = "#257de0", "#f47230", "#7a7a7a", "#191919", "#666666"


# %% 1. Load and aggregate: RMS per (k, random order, held-out group), then median over groups and orders
panels = {name: curve(d) for name, d in load_learning_curves("EpICL").items()}
for name, (per, summary) in panels.items():
    summary.assign(domain=name).to_csv(RESULTS.tables / f"learning_curve_summary_{name}.csv", index=False)
    print(name)
    print(summary[["k", "rmse_median", "sd_total_median", "sd_epistemic_median", "sd_aleatoric_median",
                   "epistemic_share_median"]].round(2).to_string(index=False))


# %% 2. Figure
SPECS = {"flask": ("A", "Flask: each cultivation held out", "Number of cultivations in training",
                   [1, 2, 4, 6, 8, 10, 12, 15, 20]),
         "reactor": ("B", "Reactor: each run held out", "Number of runs in training", list(range(1, 8)))}
fig, axes = plt.subplots(1, 2, figsize=figure_size(170, 80))
for axis, (name, (letter, title, xlabel, ticks)) in zip(axes, SPECS.items()):
    s = panels[name][1]
    ends = {}
    for part, color, ls, label in (("sd_epistemic", EPI, "-", "epistemic SD"), ("sd_aleatoric", ALE, "-", "aleatoric SD"),
                                   ("rmse", ERR, "--", "RMSE")):
        if part != "rmse":
            axis.fill_between(s["k"], s[f"{part}_q25"], s[f"{part}_q75"], color=color, alpha=0.15, lw=0)
        axis.plot(s["k"], s[f"{part}_median"], color=color, ls=ls, lw=1.6 if part != "rmse" else 1.1,
                  marker="o" if part != "rmse" else None, markersize=3.2, markeredgecolor="white",
                  markeredgewidth=0.5, zorder=3)
        ends[label] = (float(s[f"{part}_median"].iloc[-1]), color)
    top = max(float(s[[f"{p}_q75" for p in ("sd_epistemic", "sd_aleatoric")]].max().max()), float(s["rmse_median"].max()))
    axis.set_ylim(0, top * 1.08)
    gap, placed = 0.075 * top * 1.08, []  # direct labels at the line ends, pushed apart by at least `gap`
    for label, (value, color) in sorted(ends.items(), key=lambda item: item[1][0]):
        position = max(value, placed[-1] + gap) if placed else value
        placed.append(position)
        axis.text(s["k"].iloc[-1] + 0.03 * ticks[-1], position, label, color=color, fontsize=6.5, va="center", ha="left")
    axis.set_xticks(ticks)
    axis.set_xlim(0.6, ticks[-1] * 1.22)
    axis.spines["bottom"].set_bounds(1, ticks[-1])
    axis.set_xlabel(xlabel)
    first, last = s.iloc[0], s.iloc[-1]
    axis.set_title(f"{title}\nepistemic share of the variance {first.epistemic_share_median:.0%} (k = {first.k:.0f})"
                   f" → {last.epistemic_share_median:.0%} (k = {last.k:.0f})", loc="left", fontsize=7.5, color=INK,
                   pad=4)
    axis.text(-0.16, 1.1, letter, transform=axis.transAxes, fontsize=PUBLICATION["text"]["panel_labelsize"],
              fontweight="bold", va="bottom")
axes[0].set_ylabel("PCN (RMS over the samples of\na held-out cultivation or run)")
handles = [Line2D([], [], color=EPI, marker="o", lw=1.6, markersize=4, label="epistemic SD (absence of similar training samples)"),
           Line2D([], [], color=ALE, marker="o", lw=1.6, markersize=4, label="aleatoric SD (irreducible component)"),
           Line2D([], [], color=ERR, ls="--", lw=1.1, label="RMSE (observed error)"),
           Patch(facecolor="#bdbdbd", alpha=0.45, edgecolor="none", label="interquartile range (held-out groups × orders)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 0.0),
           columnspacing=1.0, handletextpad=0.4)
fig.subplots_adjust(left=0.1, right=0.97, top=0.8, bottom=0.25, wspace=0.28)
print(save_figure_triplet(fig, RESULTS.figures, STEM)[-1])
