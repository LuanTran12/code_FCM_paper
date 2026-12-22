"""Plotting and data checks for Supplement S4."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
from scipy import stats

from final_publication import (
    draw_prediction_interval,
    figure_size,
    ordinary_ols_prediction,
    panel_label,
)


def plot_s4_per_cell(
    data: pd.DataFrame,
    construct_order: list[str],
    construct_labels: dict[str, str],
    construct_colors: dict[str, str],
    panel_label_size: float,
):
    """Plot the three all-time associations with extracted DNA per cell."""
    relationships = [
        (
            "A", "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
            "qPCR derived pDNA\n[Mbp chromosome equivalent$^{-1}$]",
            "FCM excess pDNA\n[Mbp cell$^{-1}$]",
        ),
        (
            "B", "extracted_pDNA_Mbp_per_cell", "FCM_excess_pDNA_Mbp_per_cell",
            "Extracted pDNA\n[Mbp cell$^{-1}$]",
            "FCM excess pDNA\n[Mbp cell$^{-1}$]",
        ),
        (
            "C", "qpcr_pdna_mbp_per_ce", "extracted_pDNA_Mbp_per_cell",
            "qPCR derived pDNA\n[Mbp chromosome equivalent$^{-1}$]",
            "Extracted pDNA\n[Mbp cell$^{-1}$]",
        ),
    ]
    figure, axes = plt.subplots(1, 3, figsize=figure_size(170, 82))
    figure.subplots_adjust(left=.115, right=.955, bottom=.29, top=.67, wspace=.60)
    statistic_rows = []
    prediction_tables = {}
    annotations = []

    for axis, (letter, x_name, y_name, xlabel, ylabel) in zip(axes, relationships):
        for construct in construct_order:
            rows = data.loc[data["construct_id"].eq(construct)]
            before = rows["time_h"].astype(float).lt(6)
            marker = "s" if construct.endswith("DH5a") else "o"
            axis.scatter(
                rows.loc[before, x_name], rows.loc[before, y_name], s=17,
                marker=marker, facecolors="none", edgecolors=construct_colors[construct],
                linewidth=.7, zorder=4,
            )
            axis.scatter(
                rows.loc[~before, x_name], rows.loc[~before, y_name], s=17,
                marker=marker, color=construct_colors[construct], edgecolor="black",
                linewidth=.2, zorder=4,
            )

        model, prediction = ordinary_ols_prediction(data, x_name, y_name)
        draw_prediction_interval(axis, prediction, x_name)
        prediction_tables[letter] = prediction.assign(panel=letter)
        if letter == "B":
            identity_max = max(float(data[x_name].max()), float(data[y_name].max()))
            axis.plot([0, identity_max], [0, identity_max], "--", color=".55",
                      linewidth=.8, zorder=2)
        if y_name == "FCM_excess_pDNA_Mbp_per_cell":
            axis.axhline(0, color=".65", linewidth=.7, zorder=0)

        # Reserve a clean upper strip for the three-line statistics block.
        y_low, y_high = axis.get_ylim()
        axis.set_ylim(y_low, y_high + .35 * (y_high - y_low))

        lines = []
        for window, part in (
            ("All", data),
            ("Before 6 h", data.loc[data["time_h"].astype(float).lt(6)]),
            ("From 6 h", data.loc[data["time_h"].astype(float).ge(6)]),
        ):
            pearson_r = float(stats.pearsonr(part[x_name], part[y_name]).statistic)
            statistic_rows.append({
                "panel": letter, "window": window, "x": x_name, "y": y_name,
                "n": len(part), "pearson_r": pearson_r,
                "ols_slope_all_samples": float(model.params[1]) if window == "All" else np.nan,
                "ols_intercept_all_samples": float(model.params[0]) if window == "All" else np.nan,
                "split_column": "time_h",
            })
            lines.append(f"{window}: r = {pearson_r:.3f}, n = {len(part)}")
        annotations.append(axis.text(
            .03, .97, "\n".join(lines), transform=axis.transAxes,
            va="top", fontsize=6.2,
        ))
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        panel_label(axis, letter, panel_label_size, x=-.14)

    handles = [
        Line2D([], [], marker="s" if c.endswith("DH5a") else "o", linestyle="none",
               markerfacecolor=construct_colors[c], markeredgecolor="black",
               markersize=4, label=construct_labels[c])
        for c in construct_order
    ] + [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor=".3", markersize=4, label="Before 6 h"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=".3",
               markeredgecolor=".3", markersize=4, label="From 6 h"),
        Line2D([], [], color="black", linewidth=1.1, label="OLS fit"),
        Patch(facecolor="black", alpha=.10, edgecolor="none",
              label="95% prediction interval"),
        Line2D([], [], color=".55", linestyle="--", linewidth=.8,
               label="Identity (Panel B)"),
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .995),
                  ncol=5, frameon=False, fontsize=6.1, columnspacing=.65,
                  handletextpad=.3)
    return figure, pd.DataFrame(statistic_rows), prediction_tables, annotations
