"""Fixed cell gating and event loading for Figure 2 and Supplement S2."""
from __future__ import annotations

from pathlib import Path

import flowkit as fk
import numpy as np

# Channel names
FSC_CHANNEL = "FSC - 456/51 - D2"
SSC_CHANNEL = "SSC - 773/56 - A1"
FSC_ASPECT_CHANNEL = "Aspect Ratio_FSC - 456/51 - D2"
SSC_ASPECT_CHANNEL = "Aspect Ratio_SSC - 773/56 - A1"
DRAQ5_CHANNEL = "375 / 642 - 702/87 - B6"

# Gating strategy for fixed cell DRAQ5 analysis
g_strat_fixed = fk.GatingStrategy()

# Gate 1: aspect ratio
dim_a = fk.Dimension("Aspect Ratio_FSC - 456/51 - D2", range_min=0.01, range_max=0.99)
dim_b = fk.Dimension("Aspect Ratio_SSC - 773/56 - A1", range_min=0.01, range_max=0.99)
rect_Aspect_ratio = fk.gates.RectangleGate("rect_Aspect_ratio", dimensions=[dim_a, dim_b])
g_strat_fixed.add_gate(rect_Aspect_ratio, gate_path=("root",))

# Gate 2: bacteria polygon
dim_e = fk.Dimension("FSC - 456/51 - D2", range_max=10000)
dim_f = fk.Dimension("SSC - 773/56 - A1", range_min=500)
vertices1 = [
    (4283.213, 149796.360),
    (781.698, 11570.669),
    (434.470, 255.783),
    (3223.953, 355.555),
    (8577.639, 1920.499),
    (21425.394, 12366.457),
    (68890.905, 126848.167)]
poly_gate_bacteria = fk.gates.PolygonGate("poly_gate_bacteria", dimensions=[dim_e, dim_f], vertices=vertices1)
g_strat_fixed.add_gate(poly_gate_bacteria, gate_path=("root", "rect_Aspect_ratio"))

# Gate 3: singlets
vertices2 = [(1994.868, 1.001),
             (1356.405, 0.962),
             (943.206, 0.800),
             (846.771, 0.539),
             (1173.728, 0.284),
             (1994.868, 0.205),
             (3230.877, 0.269),
             (4751.659, 0.490),
             (4314.834, 0.795),
             (3230.877, 0.942)]
poly_gate_singlets = fk.gates.PolygonGate("poly_gate_singlets", dimensions=[dim_e, dim_a], vertices=vertices2)
g_strat_fixed.add_gate(poly_gate_singlets, gate_path=("root", "rect_Aspect_ratio", "poly_gate_bacteria"))

# Gate 4: DRAQ5 positive cells
dim_c = fk.Dimension("FSC - 456/51 - D2", range_min=500)
dim_d = fk.Dimension("375 / 642 - 702/87 - B6", range_min=1000)
rect_DRAQ5_FSC = fk.gates.RectangleGate("rect_DRAQ5_FSC", dimensions=[dim_c, dim_d])
g_strat_fixed.add_gate(rect_DRAQ5_FSC, gate_path=("root", "rect_Aspect_ratio", "poly_gate_bacteria", "poly_gate_singlets"))


def load_single_fcs_sample(fcs_path):
    """Load one FCS file from a direct file path."""
    if not fcs_path:
        raise ValueError("Empty FCS path")
    if not Path(fcs_path).is_file():
        raise FileNotFoundError(f"Expected a single FCS file path, got: {fcs_path}")
    return fk.Sample(str(fcs_path), filename_as_id=True)


def gated_draq5_values(fcs_path, use_normalized_signal=False):
    """Return the gated DRAQ5 values (positive and finite) of one explicit FCS file path."""
    sample = load_single_fcs_sample(fcs_path)
    result = g_strat_fixed.gate_sample(sample)
    mask = result.get_gate_membership("rect_DRAQ5_FSC")
    gated_df = sample.as_dataframe(source="raw").loc[mask].copy()
    draq5_values = gated_df[DRAQ5_CHANNEL].to_numpy(dtype=float).ravel()
    if use_normalized_signal:
        fsc_values = gated_df[FSC_CHANNEL].to_numpy(dtype=float).ravel()
        values = np.divide(draq5_values, fsc_values, out=np.full(draq5_values.shape, np.nan, dtype=float),
                           where=np.isfinite(draq5_values) & np.isfinite(fsc_values) & (fsc_values > 0))
    else:
        values = draq5_values
    return values[np.isfinite(values) & (values > 0)]
