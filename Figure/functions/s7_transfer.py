"""Strain transfer plots and summary statistics for Supplement S7."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from final_publication import figure_size, panel_label
from interval_display import capped_range, mark_cut_intervals


def prediction_summary(frame):
    """n, Pearson r, R2, RMSE, MAE, bias, negative predictions, nominal 95 % coverage and mean interval width.

    Coverage and width use the interval columns lower_95 / upper_95 (GPR: mean +- 1.96 SD, the same values as the
    former +- 1.96 x prediction_std rule; EpICL: its asymmetric 95 % interval).
    """
    y, p = frame.observed.to_numpy(float), frame.predicted.to_numpy(float)
    residual = p - y
    lower, upper = frame.lower_95.to_numpy(float), frame.upper_95.to_numpy(float)
    return dict(n=len(y), n_cultivations=frame.group_id.nunique(),
                pearson_r=float(np.corrcoef(y, p)[0, 1]) if np.std(y) and np.std(p) else np.nan,
                r2=float(r2_score(y, p)) if len(y) > 1 else np.nan,
                rmse=float(np.sqrt(np.mean(residual**2))), mae=float(np.mean(abs(residual))),
                bias=float(np.mean(residual)), n_negative_predictions=int((p < 0).sum()),
                nominal_95_coverage=float(np.mean((y >= lower) & (y <= upper))),
                mean_interval_width=float(np.mean(upper - lower)))


def summarise(predictions, by=()):
    """prediction_summary per group; the `by` keys become columns."""
    rows = []
    for keys, frame in predictions.groupby(list(by), sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **prediction_summary(frame)})
    return pd.DataFrame(rows)


def plot_strain_transfer_final(predictions, metrics, panel_size):
    """Plot forward and reverse strain transfer plus r and MAE summaries."""
    colors = {"Forward": "#9467BD", "Reverse": "#26456E"}
    figure, axes = plt.subplots(2, 2, figsize=figure_size(170, 118))
    figure.subplots_adjust(left=.10, right=.98, bottom=.12, top=.95,
                           wspace=.35, hspace=.52)
    x_max = predictions["observed"].max()
    interval_low, interval_high = capped_range(max(x_max, predictions["predicted"].max()),
                                               predictions["lower_95"].min(), predictions["upper_95"].max())
    y_low = min(0, interval_low)
    y_high = max(x_max, interval_high)
    for axis, direction in zip(axes[0], ("Forward", "Reverse")):
        rows = predictions.loc[predictions["scenario"].eq(direction)]
        early = rows["time_window"].eq("before 6 h")
        axis.vlines(rows["observed"], rows["lower_95"], rows["upper_95"],
                    color=colors[direction], linewidth=.45, alpha=.35)
        axis.scatter(rows.loc[early, "observed"], rows.loc[early, "predicted"],
                     facecolors="none", edgecolors=colors[direction], s=18, linewidth=.8)
        axis.scatter(rows.loc[~early, "observed"], rows.loc[~early, "predicted"],
                     color=colors[direction], edgecolor="black", s=18, linewidth=.25)
        axis.plot([0, x_max], [0, x_max], "--", color="0.55", linewidth=.8)
        axis.axhline(0, color="0.7", linewidth=.6)
        axis.set(xlim=(0, x_max * 1.04), ylim=(y_low * 1.04, y_high * 1.04),
                 xlabel="Observed qPCR PCN [-]", ylabel="GPR predicted qPCR PCN [-]")
        mark_cut_intervals(axis, rows["observed"], rows["lower_95"], rows["upper_95"], color=colors[direction])
        row = metrics.loc[(metrics["direction"].eq(direction)) &
                          (metrics["model"].eq("Transfer"))].iloc[0]
        axis.text(.04, .96, f"r = {row.pearson_r:.3f}\nn = {int(row.n)}",
                  transform=axis.transAxes, va="top", fontsize=7)

    directions = ["Forward", "Reverse"]
    models = ["Transfer", "Reference LOCO"]
    positions = np.arange(2)
    width = .36
    for axis, metric, ylabel in ((axes[1, 0], "pearson_r", "Pearson r"),
                                  (axes[1, 1], "mae", "MAE [PCN]")):
        for offset, model, hatch in ((-.18, models[0], None), (.18, models[1], "////")):
            values = [metrics.loc[(metrics.direction.eq(d)) & (metrics.model.eq(model)), metric].iloc[0]
                      for d in directions]
            axis.bar(positions + offset, values, width, color="0.65" if hatch is None else "white",
                     edgecolor="0.3", hatch=hatch, linewidth=.6, label=model)
        axis.set_xticks(positions, directions)
        axis.set_ylabel(ylabel)
        axis.set_xlim(-.65, 1.65)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 1].legend(frameon=False, fontsize=7, ncol=2)
    for letter, axis in zip("ABCD", axes.flat):
        panel_label(axis, letter, panel_size, x=-.18)
    return figure
