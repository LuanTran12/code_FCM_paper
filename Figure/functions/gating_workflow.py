"""Count events retained by each gate in the supplied FlowKit strategy for Supplement S2."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

FCS_NAME_PATTERN = re.compile(r"^(\d{4}_\d{2}_\d{2})_([A-H]\d{2})_\d+_([A-Za-z0-9]+)\.fcs$", re.IGNORECASE)


def gate_sequence(strategy) -> list[dict]:
    """Return the gates of a FlowKit strategy in hierarchy order with their parent."""
    sequence = []
    for gate_name, gate_path in strategy.get_gate_ids():
        gate = strategy.get_gate(gate_name, gate_path=gate_path)
        sequence.append({
            "gate_name": gate_name,
            "gate_path": gate_path,
            "parent": gate_path[-1],
            "gate_type": type(gate).__name__,
            "channels": [dimension.id for dimension in gate.dimensions],
        })
    return sequence


def gated_event_table(sample, strategy) -> pd.DataFrame:
    """Raw event matrix with one boolean ``in_<gate>`` column per gate.

    Membership is taken from FlowKit, so it is identical to the membership
    used by the analysis scripts. ``in_root`` marks all recorded events.
    """
    result = strategy.gate_sample(sample)
    events = sample.as_dataframe(source="raw")
    if isinstance(events.columns, pd.MultiIndex):
        events.columns = events.columns.get_level_values(0)
    events = events.copy()
    events["in_root"] = True
    for gate in gate_sequence(strategy):
        events[f"in_{gate['gate_name']}"] = np.asarray(
            result.get_gate_membership(gate["gate_name"], gate_path=gate["gate_path"]), dtype=bool,
        )
    return events


def gating_step_summary(events: pd.DataFrame, strategy, signal_channel: str) -> pd.DataFrame:
    """Events in parent and gate, percentages, and the signal of the gated events."""
    total = len(events)
    rows = [{
        "gate_name": "root", "parent": "", "gate_type": "", "channels": "",
        "n_parent": total, "n_gate": total, "percent_of_parent": 100.0, "percent_of_total": 100.0,
    }]
    for gate in gate_sequence(strategy):
        n_parent = int(events[f"in_{gate['parent']}"].sum())
        n_gate = int(events[f"in_{gate['gate_name']}"].sum())
        rows.append({
            "gate_name": gate["gate_name"], "parent": gate["parent"], "gate_type": gate["gate_type"],
            "channels": " vs ".join(gate["channels"]),
            "n_parent": n_parent, "n_gate": n_gate,
            "percent_of_parent": 100 * n_gate / n_parent if n_parent else np.nan,
            "percent_of_total": 100 * n_gate / total if total else np.nan,
        })
    summary = pd.DataFrame(rows)
    for row_index, gate_name in enumerate(summary["gate_name"]):
        values = events.loc[events[f"in_{gate_name}"], signal_channel].to_numpy(float)
        summary.loc[row_index, "signal_mean"] = float(np.mean(values)) if values.size else np.nan
        summary.loc[row_index, "signal_median"] = float(np.median(values)) if values.size else np.nan
    return summary
