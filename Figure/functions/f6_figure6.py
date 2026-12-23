"""Figure 6 plotting with model intervals and horizontal qPCR error bars.

The vertical intervals are drawn from the columns lower_95 / upper_95 (GPR: mean +- 1.96 SD; EpICL: its asymmetric
95 % interval) and the model name is the parameter model_label.
"""

from __future__ import annotations

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from f5_errorbar_figures import GPR_INTERVAL_COLOR, add_horizontal_qpcr_bars
from final_publication import figure_size


def plot_figure6(
    plot_data: pd.DataFrame,
    keep_qpcr_bars: bool,
    model_label: str = "GPR",
):
    """Replot frozen Figure 6 with neutral intervals and a condition-only legend."""
    colors = {
        "R1_Bioreactor4": "#666666",
        "R2_Bioreactor4": "#56B4E9",
        "R3_Bioreactor4": "#E69F00",
        "R4_Bioreactor4": "#D55E5E",
    }
    labels = {
        "R1_Bioreactor4": "20 g L$^{-1}$, non-induced",
        "R2_Bioreactor4": "10 g L$^{-1}$",
        "R3_Bioreactor4": "20 g L$^{-1}$",
        "R4_Bioreactor4": "40 g L$^{-1}$",
    }
    figure, axis = plt.subplots(figsize=figure_size(85, 78))
    figure.subplots_adjust(left=.22, right=.98, bottom=.19, top=.63)
    handles = []
    for group, label in labels.items():
        rows = plot_data.loc[plot_data["group_id"].eq(group)]
        vertical = axis.vlines(
            rows["observed"], rows["lower_95"], rows["upper_95"],
            colors=GPR_INTERVAL_COLOR, linewidth=.8, alpha=1.0, zorder=1,
        )
        vertical.set_gid("interval_bar")
        if keep_qpcr_bars:
            add_horizontal_qpcr_bars(
                axis, rows, "observed", "predicted",
                "qpcr_lower", "qpcr_upper",
            )
        points = axis.scatter(
            rows["observed"], rows["predicted"], s=20,
            color=colors[group], edgecolor="black", linewidth=.25, zorder=3,
        )
        points.set_gid("data_marker")
        handles.append(Line2D(
            [], [], marker="o", linestyle="none", markersize=4.5,
            markerfacecolor=colors[group], markeredgecolor="black",
            markeredgewidth=.25, label=label,
        ))

    x_upper = float(
        np.ceil(plot_data["qpcr_upper"].max() / 50.0) * 50.0
    )
    lower = float(plot_data["lower_95"].min())
    upper = float(plot_data["upper_95"].max())
    y_low = min(0.0, lower)
    y_high = max(x_upper, upper)
    identity_end = min(x_upper, y_high)
    identity = axis.plot(
        [0, identity_end], [0, identity_end], "--",
        color=".55", linewidth=.8, zorder=0,
    )[0]
    identity.set_gid("identity_line")
    zero = axis.axhline(0, color=".75", linewidth=.6, zorder=0)
    zero.set_gid("zero_line")
    axis.set(
        xlabel="Observed qPCR derived PCN [-]",
        ylabel=f"{model_label} predicted PCN [-]",
        xlim=(0, x_upper), ylim=(y_low, y_high),
    )
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))
    r_value = float(stats.pearsonr(plot_data["observed"], plot_data["predicted"]).statistic)
    mae = float(np.mean(np.abs(plot_data["predicted"] - plot_data["observed"])))
    text = axis.text(
        .04, .96, f"r = {r_value:.3f}\nMAE = {mae:.1f}\nn = {len(plot_data)}",
        transform=axis.transAxes, ha="left", va="top", fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .92, "pad": .8},
        gid="statistics",
    )
    legend = figure.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(.50, .995),
        ncol=4, frameon=False, fontsize=6.2,
        handletextpad=.30, columnspacing=.55,
    )
    metrics = {"pearson_r": r_value, "mae": mae, "n": len(plot_data)}
    return figure, axis, legend, metrics, text


# Figure 6 display settings
FIGURE6_XLIM, FIGURE6_YLIM = (0, 350), (-40, 310)
FIGURE6_INTERVAL_ALPHA, FIGURE6_INTERVAL_LINEWIDTH = .22, .45


def apply_figure6_display(figure, axis) -> dict:
    """Apply the final presentation of Figure 6 without changing any plotted value.

    Size 85 mm x 100 mm; x 0 to 350 and y -40 to 310 PCN (equal spans, square plotting area, so the identity line
    keeps its visual meaning); the axes cross at the origin so negative predictions are visible below the x axis;
    the vertical 95 % prediction intervals are drawn light (alpha 0.22, linewidth 0.45), the horizontal qPCR
    ranges keep their styling. Interval tails beyond the y range are clipped by the plotting window.
    Returns the number of vertical and horizontal uncertainty collections that were found.
    """
    from matplotlib.collections import LineCollection

    figure.set_size_inches(85 / 25.4, 100 / 25.4, forward=True)
    figure.subplots_adjust(left=.22, right=.98, bottom=.15, top=.78)
    vertical = horizontal = 0
    for collection in axis.collections:
        if not isinstance(collection, LineCollection) or collection.get_gid() != "interval_bar":
            continue
        segments = collection.get_segments()
        if not segments:
            continue
        segment = np.asarray(segments[0], dtype=float)
        if abs(segment[-1, 1] - segment[0, 1]) > abs(segment[-1, 0] - segment[0, 0]):
            collection.set_alpha(FIGURE6_INTERVAL_ALPHA)
            collection.set_linewidth(FIGURE6_INTERVAL_LINEWIDTH)
            vertical += 1
        else:
            horizontal += 1
    if vertical != 4 or horizontal != 4:
        raise RuntimeError(f"Expected four vertical and four horizontal uncertainty collections, "
                           f"found {vertical} and {horizontal}.")
    axis.set_xlim(*FIGURE6_XLIM)
    axis.set_ylim(*FIGURE6_YLIM)
    axis.set_xticks(np.arange(0, 351, 50))
    axis.set_yticks(np.arange(0, 301, 50))
    axis.set_aspect("equal", adjustable="box")
    axis.spines["bottom"].set_position(("data", 0))
    axis.spines["left"].set_position(("data", 0))
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.xaxis.set_label_coords(.5, -.055, transform=axis.transAxes)   # x label at the panel bottom
    return {"vertical_collections": vertical, "horizontal_collections": horizontal}
