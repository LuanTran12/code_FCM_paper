"""Bioreactor 4 calculations for Figure 4 and Supplement S5."""

from __future__ import annotations

import numpy as np
import pandas as pd


def qpcr_pdna_mbp_per_ce(pcn, plasmid_size_kbp):
    """qPCR derived pDNA [Mbp chromosome equivalent^-1] = PCN x plasmid size [kbp] / 1000 (apply also to bounds)."""
    return np.asarray(pcn, dtype=float) * np.asarray(plasmid_size_kbp, dtype=float) / 1000.0


def br4_fcm_excess(reactor: pd.DataFrame) -> pd.DataFrame:
    """BR4 FCM excess pDNA [Mbp cell^-1] on the 4.56 Mbp chromosome scale.

    excess = Mean_MFI_equivalent_Mbp minus Mean_MFI_equivalent_Mbp of BR4 R1 (non induced run) at the same
    time_h. Rows without an R1 value at the same time get NaN (no interpolation).
    """
    br4 = reactor.loc[reactor["experiment"].eq("Bioreactor4")].copy()
    r1 = br4.loc[br4["reactor"].eq("R1")].set_index("time_h")["Mean_MFI_equivalent_Mbp"]
    if r1.index.duplicated().any():
        raise RuntimeError("Duplicate BR4 R1 time points.")
    br4["DNA_Mbp_per_cell_4p56"] = br4["Mean_MFI_equivalent_Mbp"]
    br4["matched_R1_DNA_Mbp_per_cell_4p56"] = br4["time_h"].map(r1)
    br4["FCM_excess_pDNA_Mbp_per_cell_4p56"] = (
        br4["DNA_Mbp_per_cell_4p56"] - br4["matched_R1_DNA_Mbp_per_cell_4p56"]
    )
    return br4


def calibration_boundaries_mbp(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert stored fluorescence class edges to Mbp with the calibration stored in the same row."""
    result = frame.copy()
    slope = pd.to_numeric(result["Calibration_fit_slope"], errors="coerce")
    intercept = pd.to_numeric(result["Calibration_fit_intercept"], errors="coerce")
    mapping = {"1C_2C": "Calibration_bin_edge_1C_2C", "2C_4C": "Calibration_bin_edge_2C_4C",
               "4C_8C": "Calibration_bin_edge_4C_8C"}
    for label, column in mapping.items():
        edge = pd.to_numeric(result[column], errors="coerce")
        result[f"boundary_{label}_Mbp"] = 10 ** ((np.log10(edge) - intercept) / slope)
    return result
