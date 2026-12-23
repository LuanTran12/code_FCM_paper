"""Figure 5 plotting and statistics by time window.

The model intervals are drawn from the columns prediction_95_low / prediction_95_high (GPR: mean +- 1.96 SD; EpICL:
its asymmetric 95 % interval) and the model name is the parameter model_label. The y range is capped
(interval_display.capped_range); intervals cut at the edge are marked with a triangle (never the case for the GPR).
"""

from __future__ import annotations


import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy import stats

from final_publication import draw_prediction_interval, figure_size
from interval_display import capped_range, mark_cut_intervals


PRODUCTION_COLOR = "#9467bd"
DH5A_COLOR = "#21355F"
PLASMID_MBP_PER_COPY = 0.01846
GPR_INTERVAL_COLOR = "#BDBDBD"
QPCR_BAR_COLOR = "#7F7F7F"


def window_statistics(
    table: pd.DataFrame,
    x: str,
    y: str,
    include_mae: bool,
) -> dict[str, float]:
    """Calculate the displayed statistics for one frozen sample window."""
    rows = table[[x, y]].dropna()
    result = {
        "n": int(len(rows)),
        "pearson_r": float(stats.pearsonr(rows[x], rows[y]).statistic),
    }
    result["mae"] = (
        float(np.mean(np.abs(rows[y] - rows[x]))) if include_mae else np.nan
    )
    return result


def _nice_upper(value: float, step: float) -> float:
    return float(np.ceil(value / step) * step)


def _nice_lower(value: float, step: float) -> float:
    return float(np.floor(value / step) * step)


def _axis_ranges(gpr: pd.DataFrame, ols_prediction: pd.DataFrame) -> dict[str, float]:
    x_step = 50.0 if gpr["observed"].max() < 600 else 100.0
    x_upper = _nice_upper(float(gpr["observed"].max()) * 1.05, x_step)
    points_max = float(max(gpr["observed"].max(), gpr["predicted"].max()))
    gpr_lower, gpr_upper = capped_range(points_max, gpr["prediction_95_low"].min(), gpr["prediction_95_high"].max())
    y_step = 50.0 if gpr_upper < 900 else 100.0
    # predicted PCN cannot be negative: hold the axis at 0 and let mark_cut_intervals flag the clipped
    # interval arms with downward triangles
    gpr_y_lower = max(0.0, _nice_lower(gpr_lower * 1.05, y_step))
    gpr_y_upper = _nice_upper(gpr_upper * 1.05, y_step)

    wb_lower = float(ols_prediction["prediction_interval_lower"].min())
    wb_upper = float(ols_prediction["prediction_interval_upper"].max())
    wb_y_lower = _nice_lower(wb_lower - 0.05 * (wb_upper - wb_lower), 2.0)
    wb_y_upper = _nice_upper(wb_upper + 0.05 * (wb_upper - wb_lower), 2.0)
    return {
        "gpr_x_min": 0.0,
        "gpr_x_max": x_upper,
        "gpr_y_min": gpr_y_lower,
        "gpr_y_max": gpr_y_upper,
        "intuitive_x_min": 0.0,
        "intuitive_x_max": x_upper * PLASMID_MBP_PER_COPY,
        "intuitive_y_min": wb_y_lower,
        "intuitive_y_max": wb_y_upper,
    }


def _mark_scatter(collection: PathCollection) -> PathCollection:
    collection.set_gid("data_marker")
    return collection


def _plot_points(axis, table: pd.DataFrame, x: str, y: str) -> None:
    styles = {
        "18460bp": (PRODUCTION_COLOR, "o"),
        "18460bp_DH5a": (DH5A_COLOR, "s"),
    }
    for construct, (color, marker) in styles.items():
        selected = table["construct_id"].eq(construct)
        _mark_scatter(
            axis.scatter(
                table.loc[selected, x],
                table.loc[selected, y],
                s=20,
                marker=marker,
                color=color,
                edgecolor="black",
                linewidth=0.3,
                zorder=4,
            )
        )


def plot_split_figure5(
    early_gpr: pd.DataFrame,
    early_intuitive: pd.DataFrame,
    late_gpr: pd.DataFrame,
    late_intuitive: pd.DataFrame,
    early_prediction: pd.DataFrame,
    late_prediction: pd.DataFrame,
    statistics: pd.DataFrame,
    publication_config: dict,
    model_label: str = "GPR",
) -> tuple[plt.Figure, list[plt.Axes], object, pd.DataFrame]:
    """Render the publication-size 2 by 2 split-window Figure 5."""
    fig, axes = plt.subplots(2, 2, figsize=figure_size(170, 142))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.14, top=0.82,
                        wspace=0.34, hspace=0.62)

    row_specs = [
        (ax_a, ax_b, early_gpr, early_intuitive, early_prediction,
         "Before 6 h", "A", "B", "before_6h"),
        (ax_c, ax_d, late_gpr, late_intuitive, late_prediction,
         "From 6 h", "C", "D", "from_6h"),
    ]
    axis_rows = []
    for gpr_axis, wb_axis, gpr, intuitive, prediction, title, gpr_letter, wb_letter, window in row_specs:
        ranges = _axis_ranges(gpr, prediction)
        ranges["window"] = window
        axis_rows.append(ranges)

        _plot_points(gpr_axis, gpr, "observed", "predicted")
        intervals = gpr_axis.vlines(
            gpr["observed"],
            gpr["prediction_95_low"],
            gpr["prediction_95_high"],
            colors="0.55",
            linewidth=0.45,
            alpha=0.20,
            zorder=1,
        )
        intervals.set_gid("interval_bar")
        identity_end = min(ranges["gpr_x_max"], ranges["gpr_y_max"])
        gpr_axis.plot([0, identity_end], [0, identity_end], "--",
                      color="0.55", linewidth=0.8, zorder=2)
        gpr_axis.axhline(0, color="0.72", linewidth=0.65, zorder=0)
        gpr_axis.set(
            xlim=(ranges["gpr_x_min"], ranges["gpr_x_max"]),
            ylim=(ranges["gpr_y_min"], ranges["gpr_y_max"]),
            xlabel="Observed qPCR derived PCN [-]",
            ylabel=f"{model_label} predicted PCN [-]",
            title=title,
        )
        mark_cut_intervals(gpr_axis, gpr["observed"], gpr["prediction_95_low"], gpr["prediction_95_high"],
                           color=GPR_INTERVAL_COLOR)

        _plot_points(
            wb_axis,
            intuitive,
            "qpcr_pdna_mbp_per_ce",
            "FCM_excess_pDNA_Mbp_per_cell",
        )
        draw_prediction_interval(wb_axis, prediction, "qpcr_pdna_mbp_per_ce")
        wb_axis.axhline(0, color="0.65", linewidth=0.7, zorder=0)
        wb_axis.set(
            xlim=(ranges["intuitive_x_min"], ranges["intuitive_x_max"]),
            ylim=(ranges["intuitive_y_min"], ranges["intuitive_y_max"]),
            xlabel="qPCR derived pDNA\n[Mbp chromosome equivalent$^{-1}$]",
            ylabel="FCM excess pDNA\n[Mbp cell$^{-1}$]",
            title=title,
        )
        wb_axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))

        gpr_stats = statistics.loc[
            statistics["window"].eq(window) & statistics["panel_type"].eq(model_label)
        ].iloc[0]
        wb_stats = statistics.loc[
            statistics["window"].eq(window)
            & statistics["panel_type"].eq("intuitive")
        ].iloc[0]
        gpr_axis.text(
            0.04, 0.96,
            f"r = {gpr_stats.pearson_r:.3f}\nn = {int(gpr_stats.n)}\nMAE = {gpr_stats.mae:.1f} PCN",
            transform=gpr_axis.transAxes, ha="left", va="top", fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
            gid="statistics",
        )
        wb_axis.text(
            0.04, 0.96,
            f"r = {wb_stats.pearson_r:.3f}\nn = {int(wb_stats.n)}",
            transform=wb_axis.transAxes, ha="left", va="top", fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.8},
            gid="statistics",
        )

        for axis, letter in ((gpr_axis, gpr_letter), (wb_axis, wb_letter)):
            axis.text(
                -0.17, 1.10, letter, transform=axis.transAxes,
                fontsize=publication_config["text"]["panel_labelsize"],
                fontweight="bold", va="bottom",
            )

    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=PRODUCTION_COLOR,
               markeredgecolor="black", markeredgewidth=0.3, markersize=4.5,
               label="BL21-derived"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor=DH5A_COLOR,
               markeredgecolor="black", markeredgewidth=0.3, markersize=4.5,
               label="DH5α"),
        Line2D([], [], linestyle="none", marker="|", markersize=9, color="0.55",
               alpha=0.35, label=f"95% prediction interval ({model_label})"),
        Line2D([], [], linestyle="--", color="0.55", linewidth=0.8,
               label="Identity"),
        Line2D([], [], color="black", linewidth=1.1, label="OLS fit"),
        Patch(facecolor="black", alpha=0.10, edgecolor="none",
              label="95% prediction interval (OLS)"),
    ]
    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
        ncol=3, frameon=False, fontsize=6.5, handletextpad=0.4,
        columnspacing=0.9,
    )
    return fig, [ax_a, ax_b, ax_c, ax_d], legend, pd.DataFrame(axis_rows)


def add_horizontal_qpcr_bars(
    axis,
    table: pd.DataFrame,
    x: str,
    y: str,
    lower: str,
    upper: str,
):
    """Add neutral sample-Delta-Ct SD bars behind the data markers."""
    values = table[[x, y, lower, upper]].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise ValueError("A requested qPCR uncertainty value is missing.")
    error = np.vstack([
        values[x].to_numpy(float) - values[lower].to_numpy(float),
        values[upper].to_numpy(float) - values[x].to_numpy(float),
    ])
    container = axis.errorbar(
        values[x], values[y], xerr=error, fmt="none",
        ecolor=QPCR_BAR_COLOR, elinewidth=.8, capsize=1.6, capthick=.8,
        alpha=.75, zorder=2,
    )
    for collection in container[2]:
        collection.set_gid("interval_bar")
    return container


def _replace_figure5_legend(figure):
    for legend in list(figure.legends):
        legend.remove()
    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=PRODUCTION_COLOR,
               markeredgecolor="black", markeredgewidth=.3, markersize=4.5,
               label="BL21-derived"),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor=DH5A_COLOR,
               markeredgecolor="black", markeredgewidth=.3, markersize=4.5,
               label="DH5α"),
        Line2D([], [], linestyle="--", color=".55", linewidth=.8,
               label="Identity"),
        Line2D([], [], color="black", linewidth=1.1, label="OLS fit"),
        Patch(facecolor="black", alpha=.10, edgecolor="none",
              label="95% prediction interval (OLS)"),
    ]
    return figure.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(.53, .985),
        ncol=3, frameon=False, fontsize=6.5, handletextpad=.4,
        columnspacing=.9,
    )


def plot_figure5(
    early_gpr: pd.DataFrame,
    early_white: pd.DataFrame,
    late_gpr: pd.DataFrame,
    late_white: pd.DataFrame,
    early_prediction: pd.DataFrame,
    late_prediction: pd.DataFrame,
    statistics_table: pd.DataFrame,
    publication_config: dict,
    keep_qpcr_bars: bool,
    model_label: str = "GPR",
):
    """Replot the frozen Figure 5 layout with clearer interval styling."""
    figure, axes, _, axis_ranges = plot_split_figure5(
        early_gpr, early_white, late_gpr, late_white,
        early_prediction, late_prediction, statistics_table, publication_config, model_label,
    )
    # The inherited label position touches the four-digit top y tick in the
    # left panels. A small, uniform shift preserves the panel labels and gives
    # the renderer the required 2 pt clearance.
    for axis in axes:
        for label in axis.texts:
            if label.get_text() in {"A", "B", "C", "D"}:
                label.set_x(-.21)
    for axis in (axes[0], axes[2]):
        for collection in axis.collections:
            if isinstance(collection, LineCollection) and collection.get_gid() == "interval_bar":
                collection.set_color(GPR_INTERVAL_COLOR)
                collection.set_linewidth(.8)
                collection.set_alpha(1.0)
                collection.set_zorder(1)
    if keep_qpcr_bars:
        for gpr_axis, wb_axis, gpr, white in (
            (axes[0], axes[1], early_gpr, early_white),
            (axes[2], axes[3], late_gpr, late_white),
        ):
            add_horizontal_qpcr_bars(
                gpr_axis, gpr, "observed", "predicted", "qpcr_lower", "qpcr_upper"
            )
            add_horizontal_qpcr_bars(
                wb_axis, white, "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
                "qpcr_pdna_lower_mbp_per_ce", "qpcr_pdna_upper_mbp_per_ce",
            )
    legend = _replace_figure5_legend(figure)
    return figure, axes, legend, axis_ranges
