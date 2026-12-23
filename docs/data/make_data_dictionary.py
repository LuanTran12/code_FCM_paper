"""Generate docs/data/data_dictionary.csv: one row per column of the three released master tables.

Usage: python docs/data/make_data_dictionary.py
Each column gets its table, type, missing share, range, unit, role in the models, source (where the value comes from
and whether the repository can regenerate it), a description and automatic data notes (identical columns, constant
columns, negative values in quantities that cannot be negative, "%" columns holding fractions).
Descriptions come from rules on the column name; the 27 model features are defined in detail in Table S1
(Figure/Table_S1.py). "to confirm" marks columns whose meaning the code does not document.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG, load_calibration, load_flask, load_reactor  # noqa: E402

OUT = Path(__file__).resolve().parent / "data_dictionary.csv"
MODEL = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
FLASK_FEATURES = set(MODEL["scatter"] + MODEL["dna"] + MODEL["biomass"])  # + plasmid_size_kbp (derived from bp)
REACTOR_FEATURES = set(MODEL["scatter"] + MODEL["dna"] + MODEL["biomass"] + MODEL["reactor_process"])

IDENTIFIERS = {
    "sample_id": "Unique sample key: <construct>__<replicate>_<t>h (flask) or R<n>_Bioreactor<k>_<t>h (reactor)",
    "run_id": "Cultivation (flask) or reactor run; the group held out in validation (group_id in the model code)",
    "biological_replicate": "Replicate label (replica1..4); shared across constructs = measurement batch with one calibration",
    "time_h": "Flask: nominal sample position 1-10 (not uniformly hours). Reactor: cultivation time [h]",
    "construct_id": "Plasmid construct (bp) or control culture; no_plasmid_1 = 1-6 h, no_plasmid_2 = 7-10 h of the same 3 cultures",
    "strain": "Host strain (BL21 derived or DH5alpha)",
    "sample_type": "plasmid-bearing or control; controls are not in the models (their features are blank)",
    "control_identity": "Which control culture a control row belongs to (to confirm)",
    "experiment": "Reactor campaign: Bioreactor2 or Bioreactor4 (four parallel runs each, one calibration per campaign)",
    "reactor": "Reactor vessel R1-R4 within the campaign",
    "Sample_label": "Lab sample label; NOT unique across campaigns (use sample_id)",
    "induction_time": "Induction time [h] (6 h; empty for Bioreactor2)",
    "induction": "Induced (1) or not (0); R1_Bioreactor4 = 0 is the non-induced control run",
    "time_since_induction_h": "Cultivation time minus induction time [h]",
    "staining_workflow": "DRAQ5 staining workflow of the run-out profile (Fixed or Live)",
    "measurement_date": "Measurement date of the run-out profile",
    "stain_batch": "DRAQ5 stain batch of the run-out profile",
}

RULES = [  # (regex, description, unit, source)
    (r"^qpcr_pcn$", "qPCR plasmid copy number per chromosome equivalent (model target)", "copies CE^-1", "lab:qPCR"),
    (r"^qpcr_sample_dct_sd$", "SD of the delta Ct of the qPCR replicate wells", "cycles", "lab:qPCR"),
    (r"^qpcr_sample_sd_only_(lower|upper)$", "PCN at -/+ 1 SD of delta Ct (error-bar end)", "copies CE^-1", "lab:qPCR"),
    (r"^plasmid_size_bp$", "Plasmid length (model feature plasmid_size_kbp = bp / 1000)", "bp", "design"),
    (r"^offline_Yield_OD600_ug_per_OD_ml$", "Plasmid extraction yield per OD unit", "ug OD^-1 mL^-1", "lab:extraction"),
    (r"^extracted_pDNA_", "Plasmid DNA from miniprep extraction (S9 target derives from it)", "see name", "lab:extraction"),
    (r"^offline_Cells_events_per_ml$", "Cell concentration (FCM events per mL); flask cell-count growth rate uses it",
     "events mL^-1", "fcs:not_released"),
    (r"^offline_OD600$", "Optical density at 600 nm (flask OD growth rate uses it)", "-", "lab:offline"),
    (r"_figure_pipeline$", "Figure 2 pipeline value (DRAQ5 gate, mean fluorescence, total DNA)", "see name",
     "fcs:released_subset"),
    (r"^FCM_excess_pDNA_Mbp_per_cell$", "Total DNA minus the mean of the plasmid-free controls at the same position",
     "Mbp cell^-1", "derived:flowpcn.intuitive"),
    (r"^(Cell|Syto9|PI|Transition) Event count$", "BacLight (SYTO9/PI) gate event count", "events", "fcs:not_released"),
    (r"^Fraction_(Syto9|PI|transition)$", "Share of BacLight events in the gate", "fraction", "fcs:not_released"),
    (r"^volume in nL", "Acquired sample volume", "nL", "fcs:not_released"),
    (r"^(FSC|SSC|SSC_FSC_ratio)_(mean|CV|IQR|P10|P90)_raw$", "Scatter statistic of gated BacLight events (Table S1)",
     "a.u. or ratio", "fcs:not_released"),
    (r"^SSC_log_GMM_", "Two-component Gaussian mixture on log SSC (low/high mean, difference, weight, separation)",
     "log a.u.", "fcs:not_released"),
    (r"^(Cell_Event_Count_DRAQ5|DRAQ5_Event_Count)$", "DRAQ5 events (does not equal the DRAQ5-positive count; to confirm)",
     "events", "fcs:not_released"),
    (r"^RAW_(MFI|Median|CV|IQR|P10|P90)_DRAQ5$", "Uncalibrated DRAQ5 fluorescence statistic", "a.u.",
     "fcs:released_subset"),
    (r"^(Mean|Median)_MFI_equivalent_Mbp$", "Mean/median DRAQ5 signal converted with the calibration (Table S1)",
     "Mbp cell^-1", "fcs:released_subset"),
    (r"^distribution_(Median|Mean|Std|IQR|P10|P90)_DNA_Mbp$", "Statistic of event-level calibrated DNA (Table S1)",
     "Mbp cell^-1", "fcs:released_subset"),
    (r"^distribution_(CV|Skewness|Kurtosis)_DNA_Mbp$", "Shape statistic of event-level calibrated DNA; unitless "
     "despite the _Mbp suffix", "-", "fcs:released_subset"),
    (r"^CE\d_count$", "Events in the 1/2/4/8 chromosome-equivalent bin", "events", "fcs:released_subset"),
    (r"^Fraction_CE\d$", "Share of events in the chromosome-equivalent bin (fitted-peak midpoints; Table S1)",
     "fraction", "fcs:released_subset"),
    (r"^Calibration_\dC_signal$", "Fitted (not median) DRAQ5 peak of the run-out standard", "a.u.", "calibration"),
    (r"^Calibration_bin_edge_", "Geometric midpoint between fitted peaks (bin edge of Fraction_CE)", "a.u.", "calibration"),
    (r"^Calibration_fit_(slope|intercept)$", "Log-log calibration fluorescence -> DNA [Mbp] of the measurement batch",
     "-", "calibration"),
    (r"^Calibration_(valid_profile|total_file)_count$", "Run-out profiles used / available for the calibration",
     "count", "calibration"),
    (r"^growth_rate_(cell_count|OD600)_h_inv$", "Backward log growth rate; first sample of a run = 0 (Table S1)",
     "h^-1", "derived:flowpcn.cohorts"),
    (r"^growth_rate_(mu|r2)$", "Fitted growth rate of the run and its R2 (to confirm)", "h^-1 / -", "lab:offline"),
    (r"^(max|final)_OD880$", "Maximum / final online OD880 of the run (uses the future; never a feature)", "-",
     "online:not_released"),
    (r"^online_", "Online reactor signal at sampling time", "see name", "online:not_released"),
    (r"^trend_1h_(\w+)_(slope|intercept|r2|n_points)$", "OLS fit of the online signal over the preceding 1 h",
     "signal h^-1 / signal / - / count", "online:not_released"),
    (r"^(net_pH_control_rate|total_pH_control_intensity|base_added_1h_per_vol|acid_added_1h_per_vol)$",
     "Acid/base addition over the preceding 1 h per reactor volume (Table S1)", "mL mL^-1 h^-1", "online:not_released"),
    (r"^(Volume_R|pH|DO|Agitation_speed|xO2|xCO2|OTR|CTR|RQ|Acid_pump_rate|Acid_volume|Base_pump_rate|Base_volume|mu)$",
     "Process value without prefix (only Bioreactor2 rows; see the online_ columns)", "see name", "online:not_released"),
    (r"^(absolute_cell_density_OD600|absolute_cell_count)$", "OD600 or cell count times reactor volume (growth rates)",
     "see name", "derived"),
    (r"^offline_", "Offline lab measurement of the reactor sample", "see name (brackets)", "lab:offline"),
    (r"^ce\d_dna_content_mbp$", "DNA content of the n-chromosome-equivalent peak (n x 4.56 Mbp; constant by design)",
     "Mbp", "design"),
    (r"^ce\d_draq5_peak_median_au$", "Median DRAQ5 signal of the n-CE run-out peak", "a.u.", "calibration"),
]
SOURCE_TEXT = {
    "identifier": "identifier / design",
    "design": "design constant",
    "lab:qPCR": "qPCR lab measurement; not regenerable from the release",
    "lab:extraction": "plasmid extraction lab measurement; not regenerable",
    "lab:offline": "offline lab measurement; not regenerable",
    "fcs:released_subset": "FCS-derived (flowpcn); regenerable only for the flask rows whose FCS files are released (Figure 2)",
    "fcs:not_released": "FCS-derived (BacLight/DRAQ5 files not released); not regenerable from the release",
    "calibration": "run-out calibration (flowpcn.calibration); regenerable for 5 of 6 flask calibration sets",
    "online:not_released": "reactor online log (not released); code in flowpcn.process_features",
    "derived": "derived in the master from other columns",
    "derived:flowpcn.intuitive": "derived (flowpcn.intuitive) from released columns",
    "derived:flowpcn.cohorts": "flask: recomputed by flowpcn.cohorts (equals the master); reactor: as stored",
}
KNOWN = {  # verified problems (review 2026-12-23), added to the automatic notes
    "online_OTR": ["R1_Bioreactor4_33h = -100 (logger sentinel) is a modelled row"],
    "trend_1h_OTR_slope": ["R1_Bioreactor4 33 h (-24.7) and 34 h (+57.6) are likely distorted by the OTR sentinel"],
}
NONNEGATIVE = re.compile(r"count|OD|events|Cells|OTR|CTR|DO$|_DO|xO2|xCO2|volume|Volume|Glycerol|yield|Yield|"
                         r"DNA_Mbp$|_Mbp$|_au$|ng/uL|\[ng\]|qpcr_pcn")


def describe(column: str):
    if column in IDENTIFIERS:
        return IDENTIFIERS[column], "-", "identifier"
    for pattern, description, unit, source in RULES:
        if re.search(pattern, column):
            return description, unit, source
    return "to confirm", "to confirm", "to confirm"


def notes(table: pd.DataFrame, column: str) -> str:
    out = []
    values = pd.to_numeric(table[column], errors="coerce")
    numeric = values.notna().sum() >= max(1, 0.5 * table[column].notna().sum())
    if numeric and values.nunique() == 1:
        out.append(f"constant ({values.dropna().iloc[0]:g})")
    if numeric:
        for other in table.columns:
            if other == column:
                continue
            o = pd.to_numeric(table[other], errors="coerce")
            both = values.notna() & o.notna()
            if both.sum() >= 10 and np.allclose(values[both], o[both], rtol=1e-6, atol=1e-9) \
                    and values[both].nunique() > 1:
                where = "" if (values.notna() == o.notna()).all() else " where both are present"
                out.append(f"same values as {other}{where}")
        excluded = ("slope", "growth", "intercept", "LN(")
        if NONNEGATIVE.search(column) and (values < 0).any() and not any(k in column for k in excluded):
            out.append(f"{int((values < 0).sum())} negative value(s), min {values.min():g}")
        if "[%]" in column and values.max() <= 1:
            out.append("holds fractions 0-1, not percent")
    out.extend(KNOWN.get(column, []))
    return "; ".join(out)


def rows_for(name: str, table: pd.DataFrame):
    for column in table.columns:
        description, unit, source = describe(column)
        values = pd.to_numeric(table[column], errors="coerce")
        numeric = values.notna().any()
        flask_model = name == "flask" and column in FLASK_FEATURES
        reactor_model = name == "reactor" and column in REACTOR_FEATURES
        role = ("model feature" if flask_model or reactor_model else
                "model target" if column == "qpcr_pcn" else
                "grouping / identifier" if source == "identifier" else "not a model input")
        if name == "flask" and column == "plasmid_size_bp":
            role = "model feature (as plasmid_size_kbp)"
        yield {"table": f"{name}_master.xlsx", "column": column, "role": role,
               "dtype": str(table[column].dtype), "missing_pct": round(100 * table[column].isna().mean(), 1),
               "min": float(values.min()) if numeric else "", "max": float(values.max()) if numeric else "",
               "unit": unit, "source": SOURCE_TEXT.get(source, source), "description": description,
               "data_notes": notes(table, column)}


def main():
    tables = {"flask": load_flask(), "reactor": load_reactor(), "calibration": load_calibration()}
    dictionary = pd.DataFrame([row for name, table in tables.items() for row in rows_for(name, table)])
    dictionary.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(dictionary)} columns, {int(dictionary['description'].eq('to confirm').sum())} to confirm, "
          f"{int(dictionary['data_notes'].ne('').sum())} with data notes")


if __name__ == "__main__":
    main()
