"""Flask cohort, FCM background and construct styling for Figure 3, S3 and S4."""

from __future__ import annotations

import numpy as np
import pandas as pd

CONSTRUCT_ORDER = ["pUC19", "6403bp", "12433bp", "18460bp", "18460bp_DH5a", "24627bp"]
CONSTRUCT_LABELS = {
    "pUC19": "2.7 kbp (pUC19)", "6403bp": "6.4 kbp", "12433bp": "12.4 kbp",
    "18460bp": "18.46 kbp", "18460bp_DH5a": "18.46 kbp (DH5α)", "24627bp": "24.6 kbp",
}
CONSTRUCT_COLORS = {
    "pUC19": "#17becf", "6403bp": "#2ca02c", "12433bp": "#ff7f0e",
    "18460bp": "#9467bd", "18460bp_DH5a": "#21355F", "24627bp": "#d62728",
}


def model_feature_columns(config: dict) -> list[str]:
    """The 22 measured V04.1 model features (scatter, DNA and growth rate columns of the model config)."""
    return config["scatter"] + config["dna"] + config["biomass"]


def qpcr_pdna_mbp_per_ce(pcn, plasmid_size_kbp):
    """qPCR derived pDNA [Mbp chromosome equivalent^-1] = PCN x plasmid size [kbp] / 1000."""
    return np.asarray(pcn, dtype=float) * np.asarray(plasmid_size_kbp, dtype=float) / 1000.0


def prepare_flask_figure_cohort(flask: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """The 210 plasmid bearing flask samples with qPCR and all model feature columns present (21 cultivations)."""
    cohort = flask.loc[
        flask["sample_type"].eq("plasmid-bearing")
        & flask["qpcr_pcn"].notna()
        & flask[feature_columns].notna().all(axis=1)
    ].rename(columns={"run_id": "group_id"})
    cohort["plasmid_size_kbp"] = pd.to_numeric(cohort["plasmid_size_bp"], errors="coerce") / 1000
    if len(cohort) != 210 or cohort["group_id"].nunique() != 21:
        raise RuntimeError("Expected 210 observations from 21 flask cultivations.")
    if cohort["sample_id"].duplicated().any():
        raise RuntimeError("Duplicate sample identifiers in the flask cohort.")
    numeric = [
        "time_h", "plasmid_size_bp", "plasmid_size_kbp", "qpcr_pcn",
        "qpcr_sample_sd_only_lower", "qpcr_sample_sd_only_upper", "FCM_excess_pDNA_Mbp_per_cell",
        "offline_Yield_OD600_ug_per_OD_ml", "offline_OD600",
        "offline_Cells_events_per_ml",
        "extracted_pDNA_ug_per_ml", "extracted_pDNA_ug_per_cell", "extracted_pDNA_Mbp_per_cell",
    ]
    for column in numeric:
        cohort[column] = pd.to_numeric(cohort[column], errors="coerce")
    cohort["target_pcn"] = cohort["qpcr_pcn"]
    cohort["qpcr_lower"] = cohort["qpcr_sample_sd_only_lower"]
    cohort["qpcr_upper"] = cohort["qpcr_sample_sd_only_upper"]
    cohort["qpcr_pdna_mbp_per_ce"] = cohort["target_pcn"] * cohort["plasmid_size_bp"] / 1e6
    cohort["time_window"] = np.where(cohort["time_h"].lt(6), "before 6 h", "from 6 h")
    required = ["target_pcn", "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
                "offline_Yield_OD600_ug_per_OD_ml", "extracted_pDNA_Mbp_per_cell"]
    if not np.isfinite(cohort[required].to_numpy(float)).all():
        raise RuntimeError("Non-finite required flask figure values.")
    return cohort.sort_values(["construct_id", "biological_replicate", "time_h"]).reset_index(drop=True)


def flask_background(flask: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD and n of the total DNA per cell [Mbp] of the control rows at each analysis time.

    The released time_h column spans both plasmid-free plates.
    """
    controls = flask.loc[flask["control_identity"].isin(["plasmid-free", "low-copy control"])]
    return (controls.groupby("time_h", as_index=False)
            .agg(background_Mbp=("total_DNA_Mbp_per_cell_figure_pipeline", "mean"),
                 background_sd_Mbp=("total_DNA_Mbp_per_cell_figure_pipeline", "std"),
                 background_n=("total_DNA_Mbp_per_cell_figure_pipeline", "count")))
