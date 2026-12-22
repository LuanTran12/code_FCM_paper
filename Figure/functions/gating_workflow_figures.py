"""Supplementary figure: gating workflow for one FCS sample.

Each panel shows the parent events of one gate as an
event-density plot with the gate drawn on top. Gate outlines are read from the
FlowKit gate objects, so the drawn gate is the gate that was applied.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

DENSITY_CMAP = "Blues"
GATE_COLOR = "#B2182B"
BAR_COLOR = "#2166AC"


def _gate_outline(gate, x_channel: str, y_channel: str, x_limits, y_limits) -> np.ndarray:
    """Closed outline of a rectangle or polygon gate in plot coordinates."""
    gate_type = type(gate).__name__
    channels = [dimension.id for dimension in gate.dimensions]
    if gate_type == "PolygonGate":
        vertices = np.asarray(gate.vertices, dtype=float)
        if channels != [x_channel, y_channel]:
            vertices = vertices[:, ::-1]
        return np.vstack([vertices, vertices[:1]])
    if gate_type == "RectangleGate":
        bounds = {dimension.id: (dimension.min, dimension.max) for dimension in gate.dimensions}
        x_min, x_max = bounds[x_channel]
        y_min, y_max = bounds[y_channel]
        x_min = x_limits[0] if x_min is None else x_min
        x_max = x_limits[1] if x_max is None else x_max
        y_min = y_limits[0] if y_min is None else y_min
        y_max = y_limits[1] if y_max is None else y_max
        return np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max], [x_min, y_min]])
    raise ValueError(f"Unsupported gate type {gate_type}")


def plot_gate_panel(ax, events, strategy, panel: dict, summary) -> dict:
    """Density of the parent events with the gate outline and event counts."""
    parent = events.loc[events[f"in_{panel['parent']}"]]
    x = parent[panel["x"]].to_numpy(float)
    y = parent[panel["y"]].to_numpy(float)
    keep = np.isfinite(x) & np.isfinite(y)
    if panel["xscale"] == "log":
        keep &= x > 0
    if panel["yscale"] == "log":
        keep &= y > 0
    hexbin = ax.hexbin(
        x[keep], y[keep], gridsize=90, cmap=DENSITY_CMAP, mincnt=1, norm=LogNorm(),
        xscale=panel["xscale"], yscale=panel["yscale"], extent=panel.get("extent"), linewidths=0,
    )
    ax.set_xscale(panel["xscale"])
    ax.set_yscale(panel["yscale"])
    if panel.get("xlim"):
        ax.set_xlim(panel["xlim"])
    if panel.get("ylim"):
        ax.set_ylim(panel["ylim"])
    for axis, scale in ((ax.xaxis, panel["xscale"]), (ax.yaxis, panel["yscale"])):
        if scale == "log":
            axis.set_minor_formatter(NullFormatter())
    gate_path = tuple(panel["gate_path"])
    gate = strategy.get_gate(panel["gate"], gate_path=gate_path)
    outline = _gate_outline(gate, panel["x"], panel["y"], ax.get_xlim(), ax.get_ylim())
    ax.plot(outline[:, 0], outline[:, 1], color=GATE_COLOR, linewidth=2)
    row = summary.set_index("gate_name").loc[panel["gate"]]
    ax.set_title(panel["title"], fontsize=15, loc="left")
    ax.text(
        0.97, 0.04, f"{int(row.n_gate)} of {int(row.n_parent)} events\n({row.percent_of_parent:.1f}% of parent)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2},
    )
    ax.set_xlabel(panel["xlabel"])
    ax.set_ylabel(panel["ylabel"])
    hidden = int((~keep).sum())
    return {"panel": panel["title"], "events_plotted": int(keep.sum()), "events_not_plotted": hidden, "hexbin": hexbin}


def plot_final_signal(ax, events, final_gate: str, signal_channel: str, xlabel: str) -> dict:
    """Histogram of the gated signal on a log axis with its mean."""
    values = events.loc[events[f"in_{final_gate}"], signal_channel].to_numpy(float)
    values = values[np.isfinite(values) & (values > 0)]
    bins = np.logspace(np.log10(values.min()), np.log10(values.max()), 120)
    ax.hist(values, bins=bins, color=BAR_COLOR, alpha=0.85)
    ax.axvline(values.mean(), color=GATE_COLOR, linewidth=2)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Events")
    ax.set_title("Gated DRAQ5 signal", fontsize=15, loc="left")
    ax.text(
        0.97, 0.95, f"n = {values.size}\nmean = {values.mean():.0f} a.u.",
        transform=ax.transAxes, ha="right", va="top", fontsize=11,
    )
    return {"n_events": int(values.size), "mean_signal": float(values.mean())}


def plot_event_funnel(ax, summary, labels: dict) -> None:
    """Horizontal bars of the events remaining after each gate."""
    names = list(summary["gate_name"])
    counts = summary["n_gate"].to_numpy(float)
    positions = np.arange(len(names))[::-1]
    ax.barh(positions, counts, color=BAR_COLOR, height=0.6)
    for position, count, percent in zip(positions, counts, summary["percent_of_total"]):
        ax.text(count, position, f"  {int(count)} ({percent:.0f}%)", va="center", fontsize=11)
    ax.set_yticks(positions)
    ax.set_yticklabels([labels.get(name, name) for name in names], fontsize=12)
    ax.set_xlim(0, counts.max() * 1.45)
    ax.set_xlabel("Events")
    ax.set_title("Events per gate", fontsize=15, loc="left")
