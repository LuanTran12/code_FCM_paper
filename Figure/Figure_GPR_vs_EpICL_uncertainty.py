"""GPR versus EpICL: does the reported uncertainty follow the actual error across the PCN range?

Data: functions/validation_sets.py, the two main validations: flask, each of the 21 cultivations held out (n = 210,
draft S6) and reactor, each of the 8 runs held out (the 112 evaluation rows of draft Table S3). Both models predict
the same samples. Samples are binned by the model's own predicted PCN (what is known at prediction time). Per bin:
grey bar = RMSE (actual error); black tick = predictive SD, root-mean-square over the bin (the uncertainty the model
reported; for a calibrated model the tick sits at the end of the bar); number at the right = coverage of the 95 %
prediction interval in the bin (nominal 0.95; GPR mean +- 1.96 SD, EpICL its own asymmetric interval).
Panel titles: overall coverage and mean negative log-likelihood (NLL, lower = better; a proper score of the whole
predictive distribution). Outputs: results/{figures,tables}/Figure_GPR_vs_EpICL_uncertainty/.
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
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))
from common.release_data import CONFIG, ResultDirectories  # noqa: E402
from final_publication import apply_publication_config, figure_size, save_figure_triplet  # noqa: E402
from validation_sets import load_validation_sets  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)
INK, INK_2, BAR, RULE = "#191919", "#666666", "#d4d4d4", "#e3e3e3"
DOMAINS = {"flask": ("flask_all", "Flask, each cultivation held out", [50, 150, 300, 500]),
           "reactor": ("all_runs", "Reactor, each run held out", [10, 50, 100])}
E18 = CODE_ROOT / "results/tables/18_epicl_paper_models"


def bin_labels(edges):
    return [f"< {edges[0]}"] + [f"{a} to {b}" for a, b in zip(edges[:-1], edges[1:])] + [f"≥ {edges[-1]}"]


# %% 1. Per-bin statistics
data = load_validation_sets()
logpdf = {  # EpICL's own log-density (Student-t warp); GPR: Gaussian
    "flask": pd.read_csv(E18 / "flask_loco_predictions.csv")[["sample_id", "logpdf"]],
    "reactor": pd.read_csv(E18 / "S8_refit_predictions_all_runs.csv").query("scenario == 'Full model'")[
        ["sample_id", "logpdf"]],
}
rows, overall = [], []
for domain, (key, _, edges) in DOMAINS.items():
    for model in ("GPR", "EpICL"):
        d = data.loc[data["key"].eq(key) & data["model"].eq(model)].copy()
        d["bin"] = pd.cut(d["predicted"], [-np.inf, *edges, np.inf], right=False, labels=bin_labels(edges))
        d["sq_err"], d["var"] = (d["predicted"] - d["observed"]) ** 2, d["prediction_std"] ** 2
        d["inside"] = ((d["observed"] >= d["lower_95"]) & (d["observed"] <= d["upper_95"])).astype(float)
        lp = (d.merge(logpdf[domain], on="sample_id", validate="one_to_one")["logpdf"] if model == "EpICL"
              else stats.norm.logpdf(d["observed"], d["predicted"], d["prediction_std"]))
        overall.append({"domain": domain, "model": model, "n": len(d), "rmse": float(np.sqrt(d["sq_err"].mean())),
                        "rms_sd": float(np.sqrt(d["var"].mean())), "coverage_95": float(d["inside"].mean()),
                        "nll": float(-np.mean(lp))})
        for b, part in d.groupby("bin", observed=False):
            rows.append({"domain": domain, "model": model, "bin": b, "n": len(part),
                         "rmse": float(np.sqrt(part["sq_err"].mean())) if len(part) else np.nan,
                         "rms_sd": float(np.sqrt(part["var"].mean())) if len(part) else np.nan,
                         "coverage_95": float(part["inside"].mean()) if len(part) else np.nan,
                         "mean_interval_width": float((part["upper_95"] - part["lower_95"]).mean())
                         if len(part) else np.nan})
per_bin, overall = pd.DataFrame(rows), pd.DataFrame(overall)
per_bin.to_csv(RESULTS.tables / "per_bin_error_and_uncertainty.csv", index=False)
overall.to_csv(RESULTS.tables / "overall_uncertainty_scores.csv", index=False)
pd.set_option("display.width", 200)
print(per_bin.round(2).to_string(index=False))
print(overall.round(3).to_string(index=False))


# %% 2. Figure: rows = domains, columns = models
fig, axes = plt.subplots(2, 2, figsize=figure_size(170, 112), gridspec_kw={"height_ratios": [5, 4]})
for r, (domain, (_, title, edges)) in enumerate(DOMAINS.items()):
    part = per_bin.loc[per_bin["domain"].eq(domain)]
    xmax = float(part[["rmse", "rms_sd"]].max().max()) * 1.5  # room for the coverage column at the right
    labels = bin_labels(edges)
    yy = np.arange(len(labels))[::-1]
    for c, model in enumerate(("GPR", "EpICL")):
        axis = axes[r, c]
        p = part.loc[part["model"].eq(model)].set_index("bin").loc[labels]
        axis.barh(yy, p["rmse"], height=0.56, color=BAR, edgecolor="none", zorder=1)
        axis.scatter(p["rms_sd"], yy, marker="|", s=110, color=INK, linewidths=1.7, zorder=3)
        for yi, (_, b) in zip(yy, p.iterrows()):
            axis.text(xmax * 0.995, yi, f"{b.coverage_95:.2f}  (n = {b.n})", ha="right", va="center", fontsize=6,
                      color=INK_2)
        axis.set_xlim(0, xmax)
        axis.spines["bottom"].set_bounds(0, xmax / 1.5)
        axis.set_xticks([t for t in axis.get_xticks() if t <= xmax / 1.5 + 1e-9])
        axis.set_ylim(-0.6, len(labels) - 0.4)
        axis.set_yticks(yy, labels if c == 0 else [""] * len(labels))
        o = overall.loc[overall["domain"].eq(domain) & overall["model"].eq(model)].iloc[0]
        axis.set_title(f"{model}: coverage {o.coverage_95:.2f}, NLL {o.nll:.2f}", loc="left", fontsize=7.5,
                       color=INK, pad=4)
        if r == 1:
            axis.set_xlabel("PCN (RMSE and RMS predictive SD per bin)")
        axis.tick_params(axis="y", length=0)
    axes[r, 0].set_ylabel(f"{title}\npredicted PCN", fontsize=7)
    axes[r, 0].text(-0.33, 1.06, "AB"[r], transform=axes[r, 0].transAxes,
                    fontsize=PUBLICATION["text"]["panel_labelsize"], fontweight="bold", va="bottom")
for c in range(2):
    axes[0, c].text(1.0, 1.0, "coverage of the 95% interval", transform=axes[0, c].transAxes, ha="right",
                    va="bottom", fontsize=6, color=INK_2)
handles = [Patch(facecolor=BAR, edgecolor="none", label="RMSE (observed error)"),
           Line2D([], [], marker="|", ls="none", color=INK, markersize=9, markeredgewidth=1.7,
                  label="predictive SD (model uncertainty)")]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.55, 0.0))
fig.suptitle("Predictive uncertainty against observed error, by predicted PCN (same held-out samples for both models)",
             fontsize=9, color=INK, x=0.02, ha="left", y=0.99)
fig.subplots_adjust(left=0.17, right=0.98, top=0.87, bottom=0.14, wspace=0.08, hspace=0.42)
print(save_figure_triplet(fig, RESULTS.figures, STEM)[-1])
