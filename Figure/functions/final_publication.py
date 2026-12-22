"""Small helpers for the manuscript figures.

The functions in this module do not load data and do not select observations.
They only apply the repository publication configuration, calculate ordinary
OLS prediction intervals, and export figures at their declared final size.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm


MM_PER_INCH = 25.4


def apply_publication_config(config: dict) -> None:
    """Apply the compact rcParams stored in ``publication_config.json``."""
    mpl.rcParams.update(config["matplotlib"])
    mpl.rcParams["savefig.bbox"] = None


def figure_size(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Convert final printed dimensions from millimetres to inches."""
    return width_mm / MM_PER_INCH, height_mm / MM_PER_INCH


def save_figure_triplet(
    figure: plt.Figure,
    output_directory: str | Path,
    stem: str,
    dpi: int = 600,
) -> list[Path]:
    """Save PDF, editable-text SVG and 600 dpi PNG without changing canvas size."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ("pdf", "svg", "png"):
        path = directory / f"{stem}.{suffix}"
        figure.savefig(path, dpi=dpi if suffix == "png" else None)
        outputs.append(path)
    return outputs


def ordinary_ols_prediction(
    data: pd.DataFrame,
    x: str,
    y: str,
    grid: np.ndarray | None = None,
    alpha: float = 0.05,
):
    """Fit ordinary OLS and return mean and individual-observation intervals."""
    clean = data[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(clean) < 3:
        raise ValueError("At least three complete observations are required.")
    design = sm.add_constant(clean[x].to_numpy(float))
    model = sm.OLS(clean[y].to_numpy(float), design).fit()
    if grid is None:
        grid = np.linspace(clean[x].min(), clean[x].max(), 250)
    grid = np.asarray(grid, dtype=float)
    prediction = model.get_prediction(sm.add_constant(grid)).summary_frame(alpha=alpha)
    result = pd.DataFrame({
        x: grid,
        "fitted": prediction["mean"].to_numpy(float),
        "mean_ci_lower": prediction["mean_ci_lower"].to_numpy(float),
        "mean_ci_upper": prediction["mean_ci_upper"].to_numpy(float),
        "prediction_interval_lower": prediction["obs_ci_lower"].to_numpy(float),
        "prediction_interval_upper": prediction["obs_ci_upper"].to_numpy(float),
    })
    return model, result


def draw_prediction_interval(
    axis: plt.Axes,
    prediction: pd.DataFrame,
    x: str,
    color: str = "black",
    label: str = "OLS fit",
) -> None:
    """Draw an OLS line with its 95% prediction interval."""
    axis.fill_between(
        prediction[x].to_numpy(float),
        prediction["prediction_interval_lower"].to_numpy(float),
        prediction["prediction_interval_upper"].to_numpy(float),
        color=color,
        alpha=0.10,
        linewidth=0,
        zorder=1,
        label="95% prediction interval",
    )
    axis.plot(
        prediction[x], prediction["fitted"], color=color, linewidth=1.1,
        zorder=2, label=label,
    )


def panel_label(axis: plt.Axes, label: str, size: float, x: float = -0.16) -> None:
    """Place one panel letter consistently outside the upper-left axis corner."""
    axis.text(
        x, 1.03, label, transform=axis.transAxes, fontsize=size,
        fontweight="bold", ha="left", va="bottom",
    )
