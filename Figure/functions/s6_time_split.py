"""Flask model (GPR or EpICL) and intuitive data processing by time window for Supplement S6.

The model intervals are drawn from the columns prediction_95_low / prediction_95_high (GPR: mean +- 1.96 SD;
EpICL: its asymmetric 95 % interval); the model name is the parameter model_label.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

from final_publication import draw_prediction_interval, figure_size, ordinary_ols_prediction
from interval_display import capped_range, mark_cut_intervals


def add_qpcr_sd(axis, table, x, y, lower, upper):
    """Add only resolved technical-replicate SD ranges as light horizontal bars."""
    values = table[[x, y, lower, upper]].apply(pd.to_numeric, errors="coerce").dropna()
    left = np.maximum(values[x] - values[lower], 0)
    right = np.maximum(values[upper] - values[x], 0)
    axis.errorbar(values[x], values[y], xerr=np.vstack([left, right]), fmt="none",
                  ecolor="0.72", elinewidth=.45, capsize=1.2, capthick=.35,
                  alpha=.45, zorder=2)


def append_sd_legend(fig):
    """Append the qPCR replicate-SD key without changing established entries."""
    if not fig.legends:
        return
    legend = fig.legends[0]
    handles = list(legend.legend_handles)
    labels = [text.get_text() for text in legend.get_texts()]
    legend.remove()
    handles.append(Line2D([], [], color="0.72", linewidth=.8))
    labels.append("qPCR technical replicate SD")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .99),
               ncol=4, frameon=False, fontsize=6.4, handletextpad=.35,
               columnspacing=.75)


def plot_flask_gpr_intuitive_split(
    gpr: pd.DataFrame,
    association: pd.DataFrame,
    construct_order: list[str],
    construct_labels: dict[str, str],
    construct_colors: dict[str, str],
    panel_label_size: float,
    width_mm: float = 170,
    height_mm: float = 80,
    split_hour: float = 6,
    panel_a_xmax: float | None = None,
    split_column: str = "time_h",
    model_label: str = "GPR",
):
    """Render the final flask comparison using one explicit split column.

    This is the established ``plot_flask_gpr_intuitive_final`` implementation
    with ``split_column`` used for open/filled symbols and window statistics.
    The returned Panel A statistics additionally include MAE per window.
    """
    required_a = {
        "observed", "predicted", "prediction_95_low", "prediction_95_high", "construct_id", split_column,
    }
    required_b = {
        "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell", "construct_id",
        split_column,
    }
    if not required_a.issubset(gpr) or not required_b.issubset(association):
        raise ValueError("The GPR or association table lacks required columns.")

    fig, axes = plt.subplots(1, 2, figsize=figure_size(width_mm, height_mm))
    fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.77, wspace=.34)
    ax_a, ax_b = axes
    split_a = gpr[split_column].astype(float).ge(split_hour)
    split_b = association[split_column].astype(float).ge(split_hour)

    for construct in construct_order:
        color = construct_colors.get(construct, "#21355F")
        marker = "s" if construct.endswith("DH5a") else "o"
        for axis, table, late, x, y in (
            (ax_a, gpr, split_a, "observed", "predicted"),
            (ax_b, association, split_b, "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell"),
        ):
            rows = table["construct_id"].eq(construct)
            axis.scatter(
                table.loc[rows & ~late, x], table.loc[rows & ~late, y],
                marker=marker, s=19, facecolors="none", edgecolors=color,
                linewidth=.8, zorder=4,
            )
            axis.scatter(
                table.loc[rows & late, x], table.loc[rows & late, y],
                marker=marker, s=19, color=color, edgecolor="black",
                linewidth=.25, zorder=4,
            )

    ax_a.vlines(
        gpr["observed"], gpr["prediction_95_low"], gpr["prediction_95_high"],
        colors="0.65", linewidth=.45, alpha=.35, zorder=1,
    )
    max_identity = max(float(gpr["observed"].max()), float(gpr["predicted"].max()))
    ax_a.plot([0, max_identity], [0, max_identity], "--", color="0.55", linewidth=.8)
    ax_a.axhline(0, color="0.72", linewidth=.7, zorder=0)
    ax_a.set_xlabel("Observed qPCR derived PCN [-]")
    ax_a.set_ylabel(f"{model_label} predicted qPCR derived PCN [-]")
    ax_a.set_xlim(0, panel_a_xmax if panel_a_xmax is not None else max_identity * 1.04)
    interval_low, interval_high = capped_range(max_identity, gpr["prediction_95_low"].min(),
                                               gpr["prediction_95_high"].max())
    y_low = min(float(interval_low), float(gpr["predicted"].min()), 0.0)
    y_high = max(float(interval_high), float(gpr["predicted"].max()), ax_a.get_xlim()[1])
    pad = .035 * (y_high - y_low)
    ax_a.set_ylim(y_low - pad, y_high + pad)
    mark_cut_intervals(ax_a, gpr["observed"], gpr["prediction_95_low"], gpr["prediction_95_high"], color="0.65")

    model, prediction = ordinary_ols_prediction(
        association, "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell"
    )
    draw_prediction_interval(ax_b, prediction, "qpcr_pdna_mbp_per_ce")
    ax_b.axhline(0, color="0.65", linewidth=.7, zorder=0)
    ax_b.set_xlabel(r"qPCR derived pDNA" "\n" r"[Mbp chromosome equivalent$^{-1}$]")
    ax_b.set_ylabel(r"FCM derived excess pDNA" "\n" r"[Mbp cell$^{-1}$]")
    ax_b.set_xlim(left=0)

    statistic_rows = []
    for panel, table, late, x, y in (
        ("A", gpr, split_a, "observed", "predicted"),
        ("B", association, split_b, "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell"),
    ):
        values = []
        for window, mask in (
            ("all", np.ones(len(table), dtype=bool)),
            (f"before_{split_hour:g}h", ~late.to_numpy()),
            (f"from_{split_hour:g}h", late.to_numpy()),
        ):
            part = table.loc[mask, [x, y]].dropna()
            r = stats.pearsonr(part[x], part[y]).statistic if len(part) >= 2 else np.nan
            mae = float(np.mean(np.abs(part[y] - part[x]))) if panel == "A" else np.nan
            statistic_rows.append({
                "panel": panel, "window": window, "n": len(part),
                "pearson_r": r, "mae": mae, "split_column": split_column,
            })
            values.append((window, len(part), r))
        text_lines = [
            f"All: r = {values[0][2]:.3f}, n = {values[0][1]}",
            f"< {split_hour:g} h: r = {values[1][2]:.3f}, n = {values[1][1]}",
            f"≥ {split_hour:g} h: r = {values[2][2]:.3f}, n = {values[2][1]}",
        ]
        axes[0 if panel == "A" else 1].text(
            .04, .96, "\n".join(text_lines),
            transform=axes[0 if panel == "A" else 1].transAxes,
            ha="left", va="top", fontsize=7,
        )

    ax_a.text(-.17, 1.03, "A", transform=ax_a.transAxes, fontsize=panel_label_size,
              fontweight="bold", ha="left", va="bottom")
    ax_b.text(-.15, 1.03, "B", transform=ax_b.transAxes, fontsize=panel_label_size,
              fontweight="bold", ha="left", va="bottom")

    legend_handles = []
    for construct in construct_order:
        if construct not in set(gpr["construct_id"]) | set(association["construct_id"]):
            continue
        legend_handles.append(Line2D(
            [0], [0], marker="s" if construct.endswith("DH5a") else "o",
            linestyle="none", markerfacecolor=construct_colors.get(construct, "#21355F"),
            markeredgecolor="black", markeredgewidth=.25, markersize=4.5,
            label=construct_labels.get(construct, construct),
        ))
    legend_handles.extend([
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor="0.35", markersize=4.5, label=f"Before {split_hour:g} h"),
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="0.35",
               markeredgecolor="0.35", markersize=4.5, label=f"From {split_hour:g} h"),
    ])
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(.52, .985),
        ncol=min(4, len(legend_handles)), frameon=False, fontsize=7,
        handletextpad=.35, columnspacing=.85,
    )
    return fig, pd.DataFrame(statistic_rows), model, prediction

