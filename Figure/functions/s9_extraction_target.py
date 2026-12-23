"""Extraction target plots for Supplement S9 (GPR or EpICL; the model name is the parameter model_label)."""

from __future__ import annotations

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np

from f5_errorbar_figures import DH5A_COLOR, GPR_INTERVAL_COLOR, PRODUCTION_COLOR
from final_publication import figure_size


REACTOR_COLORS = {
    "R1_Bioreactor4": "#666666",
    "R2_Bioreactor4": "#56B4E9",
    "R3_Bioreactor4": "#E69F00",
    "R4_Bioreactor4": "#D55E5E",
}
REACTOR_LABELS = {
    "R1_Bioreactor4": r"20 g L$^{-1}$, non-induced",
    "R2_Bioreactor4": r"10 g L$^{-1}$",
    "R3_Bioreactor4": r"20 g L$^{-1}$",
    "R4_Bioreactor4": r"40 g L$^{-1}$",
}


def _limits(table):
    low = float(np.nanmin(np.r_[table["observed"], table["prediction_95_low"], 0.0]))
    high = float(np.nanmax(np.r_[table["observed"], table["prediction_95_high"], 0.0]))
    span = max(high - low, 1.0)
    return low - 0.035 * span, high + 0.035 * span


def _panel_base(axis, table, statistics, letter, panel_label_size, model_label="GPR"):
    low, high = _limits(table)
    interval = axis.vlines(
        table["observed"], table["prediction_95_low"], table["prediction_95_high"],
        color=GPR_INTERVAL_COLOR, linewidth=0.8, alpha=1.0, zorder=1,
    )
    interval.set_gid("prediction_interval")
    identity = axis.plot([low, high], [low, high], "--", color="0.55",
                         linewidth=0.8, zorder=0)[0]
    identity.set_gid("identity")
    zero = axis.axhline(0, color="0.78", linewidth=0.6, zorder=0)
    zero.set_gid("zero_line")
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal", adjustable="box")
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))
    axis.set_xlabel("Observed extracted pDNA\n" + r"[Mbp cell$^{-1}$]")
    axis.set_ylabel(f"{model_label} predicted extracted pDNA\n" + r"[Mbp cell$^{-1}$]")
    axis.text(
        0.04, 0.86,
        f"r = {statistics['r']:.3f}\n"
        f"MAE = {statistics['MAE']:.2f} Mbp cell$^{{-1}}$\n"
        f"n = {int(statistics['n'])}",
        transform=axis.transAxes, ha="left", va="top", fontsize=7,
        gid="statistics",
    )
    axis.text(
        0.01, 0.98, letter, transform=axis.transAxes,
        fontsize=panel_label_size, fontweight="bold", ha="left", va="top",
        gid="panel_label",
    )
    return low, high


def plot_s9_extraction_target(flask, reactor, statistics, publication, model_label="GPR"):
    """Plot the saved extraction-target predictions without changing values."""
    figure, axes = plt.subplots(1, 2, figsize=figure_size(170, 95))
    figure.subplots_adjust(left=0.15, right=0.96, bottom=0.17, top=0.80, wspace=0.46)
    panel_size = publication["text"]["panel_labelsize"]
    stats = statistics.set_index("shown_in")
    limits = {
        "A": _panel_base(axes[0], flask, stats.loc["S9 A"], "A", panel_size, model_label),
        "B": _panel_base(axes[1], reactor, stats.loc["S9 B"], "B", panel_size, model_label),
    }

    flask_styles = {
        "BL21-derived": (PRODUCTION_COLOR, "o", "BL21-derived"),
        "DH5alpha": (DH5A_COLOR, "s", "DH5α"),
    }
    for group, (color, marker, _) in flask_styles.items():
        rows = flask.loc[flask["strain_group"].eq(group)]
        axes[0].scatter(
            rows["observed"], rows["predicted"], s=18, marker=marker,
            facecolor=color, edgecolor="black", linewidth=0.25, zorder=3,
        )
    flask_handles = [
        Line2D([], [], linestyle="none", marker=marker, markersize=4.5,
               markerfacecolor=color, markeredgecolor="black", markeredgewidth=0.3,
               label=label)
        for color, marker, label in flask_styles.values()
    ]
    legend_a = axes[0].legend(
        handles=flask_handles, loc="lower center", bbox_to_anchor=(0.5, 1.025),
        ncol=2, frameon=False, fontsize=6.2, handletextpad=0.35,
        columnspacing=0.8, borderaxespad=0,
    )
    legend_a.set_gid("panel_legend")

    for run in REACTOR_LABELS:
        rows = reactor.loc[reactor["group_id"].eq(run)]
        axes[1].scatter(
            rows["observed"], rows["predicted"], s=18, marker="o",
            facecolor=REACTOR_COLORS[run], edgecolor="black", linewidth=0.25,
            zorder=3,
        )
    reactor_handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=4.5,
               markerfacecolor=REACTOR_COLORS[run], markeredgecolor="black",
               markeredgewidth=0.3, label=REACTOR_LABELS[run])
        for run in REACTOR_LABELS
    ]
    legend_b = axes[1].legend(
        handles=reactor_handles, loc="lower center", bbox_to_anchor=(0.5, 1.025),
        ncol=2, frameon=False, fontsize=6.2, handletextpad=0.30,
        columnspacing=0.55, borderaxespad=0,
    )
    legend_b.set_gid("panel_legend")
    return figure, axes, (legend_a, legend_b), limits

