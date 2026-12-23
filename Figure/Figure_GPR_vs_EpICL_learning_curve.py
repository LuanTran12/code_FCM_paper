"""GPR versus EpICL: prediction error and the two parts of the uncertainty as the training data grow.

Same quantities and design as Figure_EpICL_uncertainty_learning_curve, for both models (functions/learning_curves.py):
flask (ML/16: 23 features; each of the 21 cultivations held out, trained on k of the other 20, 5 random orders) and
reactor (ML/20 GPR, ML/19 EpICL: the 26 features of Fig 6; each of the 8 runs held out, trained on k of the other 7,
10 random orders; identical orders for both models). The largest k is the leave-one-out model of the paper.
Lines = median over held-out groups and random orders of the root-mean-square over the held-out samples: epistemic SD
(blue), aleatoric SD (orange), prediction error (RMSE, grey dashed); bands = interquartile range. Both panels of a row
share the y axis. EpICL: its own split. GPR: aleatoric = the fitted white noise (one value per fitted model),
epistemic = the posterior SD of the fitted function.
Outputs: results/{figures,tables}/Figure_GPR_vs_EpICL_learning_curve/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
EPI, ALE, ERR, INK = "#257de0", "#f47230", "#7a7a7a", "#191919"
MODELS = ("GPR", "EpICL")
ROWS = {"flask": ("flask", "cultivation", "Number of cultivations in training", [1, 2, 4, 6, 8, 10, 12, 15, 20]),
        "reactor": ("reactor", "run", "Number of runs in training", list(range(1, 8)))}
PARTS = (("sd_epistemic", EPI, "-", "epistemic SD"), ("sd_aleatoric", ALE, "-", "aleatoric SD"),
         ("rmse", ERR, "--", "RMSE"))


# %% 1. Learning curves of both models
summaries = {}
for model in MODELS:
    for domain, d in load_learning_curves(model).items():
        summaries[model, domain] = curve(d)[1]
table = pd.concat([s.assign(model=m, domain=d) for (m, d), s in summaries.items()], ignore_index=True)
table.to_csv(RESULTS.tables / "learning_curve_summary.csv", index=False)
ends = table.loc[table.groupby(["model", "domain"])["k"].transform(lambda k: k.isin([k.min(), k.max()]))]
print(ends[["domain", "model", "k", "rmse_median", "sd_epistemic_median", "sd_aleatoric_median",
            "epistemic_share_median"]].round(2).to_string(index=False))


# %% 2. Figure: rows = flask / reactor, columns = GPR / EpICL, shared y axis per row
fig, axes = plt.subplots(2, 2, figsize=figure_size(170, 140), sharey="row")
for row, (domain, (name, group, xlabel, ticks)) in enumerate(ROWS.items()):
    top = max(max(float(summaries[m, domain][[f"{p}_q75" for p in ("sd_epistemic", "sd_aleatoric")]].max().max()),
                  float(summaries[m, domain]["rmse_median"].max())) for m in MODELS)
    for col, model in enumerate(MODELS):
        axis, s = axes[row, col], summaries[model, domain]
        line_ends = {}
        for part, color, ls, label in PARTS:
            if part != "rmse":
                axis.fill_between(s["k"], s[f"{part}_q25"], s[f"{part}_q75"], color=color, alpha=0.15, lw=0)
            axis.plot(s["k"], s[f"{part}_median"], color=color, ls=ls, lw=1.6 if part != "rmse" else 1.1,
                      marker="o" if part != "rmse" else None, markersize=3.2, markeredgecolor="white",
                      markeredgewidth=0.5, zorder=3)
            line_ends[label] = (float(s[f"{part}_median"].iloc[-1]), color)
        axis.set_ylim(0, top * 1.08)
        gap, placed = 0.075 * top * 1.08, []  # direct labels at the line ends, pushed apart by at least `gap`
        for label, (value, color) in sorted(line_ends.items(), key=lambda item: item[1][0]):
            position = max(value, placed[-1] + gap) if placed else value
            placed.append(position)
            axis.text(s["k"].iloc[-1] + 0.03 * ticks[-1], position, label, color=color, fontsize=6.5, va="center")
        axis.set_xticks(ticks)
        axis.set_xlim(0.6, ticks[-1] * 1.22)
        axis.spines["bottom"].set_bounds(1, ticks[-1])
        axis.set_xlabel(xlabel)
        axis.set_title(f"{model} · {name}, each {group} held out", loc="left", fontsize=7.5, color=INK, pad=4)
        axis.text(-0.16 if col == 0 else -0.08, 1.06, "ABCD"[2 * row + col], transform=axis.transAxes,
                  fontsize=PUBLICATION["text"]["panel_labelsize"], fontweight="bold", va="bottom")
    axes[row, 0].set_ylabel(f"PCN (RMS over the samples\nof a held-out {group})")
handles = [Line2D([], [], color=EPI, marker="o", lw=1.6, markersize=4, label="epistemic SD (absence of similar training samples)"),
           Line2D([], [], color=ALE, marker="o", lw=1.6, markersize=4, label="aleatoric SD (irreducible component)"),
           Line2D([], [], color=ERR, ls="--", lw=1.1, label="RMSE (observed error)"),
           Patch(facecolor="#bdbdbd", alpha=0.45, edgecolor="none", label="interquartile range (held-out groups × orders)")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0),
           columnspacing=1.5, handletextpad=0.4)
fig.subplots_adjust(left=0.1, right=0.97, top=0.94, bottom=0.15, wspace=0.12, hspace=0.42)
print(save_figure_triplet(fig, RESULTS.figures, STEM)[-1])
