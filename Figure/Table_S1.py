"""Supplementary Table S1: definitions and formulae of the 27 features of the V04 Gaussian process models.

The feature names, their family and the flask and reactor model membership come from config/gpr.json.
Source columns point to the implementations in Data_extraction/flowpcn. The reactor model reads
the precomputed process features from the released reactor master.
"""

# %% 1. Imports and the V04 feature configuration
import json
import sys
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

from common.release_data import CONFIG, ResultDirectories  # noqa: E402

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
MODEL_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))

FAMILIES = {"scatter": "Scatter", "dna": "DRAQ5", "biomass": "Growth rates",
            "flask_context": "Plasmid size", "reactor_process": "Process"}
flask_features = MODEL_CONFIG["scatter"] + MODEL_CONFIG["dna"] + MODEL_CONFIG["biomass"] + MODEL_CONFIG["flask_context"]
reactor_features = (MODEL_CONFIG["scatter"] + MODEL_CONFIG["dna"] + MODEL_CONFIG["biomass"]
                    + MODEL_CONFIG["reactor_process"])
table = pd.DataFrame([
    {"family": family, "column_name": name}
    for key, family in FAMILIES.items() for name in MODEL_CONFIG[key]
])
table["used_in_flask_model"] = table["column_name"].isin(flask_features).map({True: "yes", False: "no"})
table["used_in_reactor_model"] = table["column_name"].isin(reactor_features).map({True: "yes", False: "no"})
if len(table) != 27 or not table["column_name"].is_unique:
    raise RuntimeError("Expected 27 unique V04 features in the model configuration.")


# %% 2. Feature definitions and corresponding functions in Data_extraction/flowpcn
PIS = ("features.py", "extract_scatter_features_from_values")
DRA = ("features.py", "extract_dna_features_from_values")
GRO = ("cohorts.py, process_features.py", "backward_log_rate, reactor_growth_rates")
EXT = ("process_features.py", "process_features_at_time")
DEFINITIONS = {
    "SSC_FSC_ratio_IQR_raw": ("IQR of event-level SSC-A/FSC-A ratio after gating", "ratio",
                              "Q75(SSC-A/FSC-A) - Q25(SSC-A/FSC-A)", *PIS),
    "SSC_FSC_ratio_P10_raw": ("10th percentile of event-level SSC-A/FSC-A ratio after gating", "ratio",
                              "Q10(SSC-A/FSC-A)", *PIS),
    "SSC_FSC_ratio_P90_raw": ("90th percentile of event-level SSC-A/FSC-A ratio after gating", "ratio",
                              "Q90(SSC-A/FSC-A)", *PIS),
    "SSC_mean_raw": ("Arithmetic mean of gated SSC-A values", "a.u.", "mean(SSC-A)", *PIS),
    "SSC_CV_raw": ("Standard deviation divided by mean of gated SSC-A values", "ratio",
                   "sample SD(SSC-A) / mean(SSC-A)", *PIS),
    "SSC_IQR_raw": ("Interquartile range of gated SSC-A values", "a.u.", "Q75(SSC-A) - Q25(SSC-A)", *PIS),
    "SSC_P90_raw": ("90th percentile of gated SSC-A values", "a.u.", "Q90(SSC-A)", *PIS),
    "Mean_MFI_equivalent_Mbp": (
        "Mean DRAQ5 intensity converted with the assigned calibration function", "Mbp cell^-1",
        "10^((log10(mean DRAQ5 signal) - calibration intercept) / calibration slope)", *DRA),
    "Median_MFI_equivalent_Mbp": (
        "Median DRAQ5 intensity converted with the assigned calibration function", "Mbp cell^-1",
        "10^((log10(median DRAQ5 signal) - calibration intercept) / calibration slope)", *DRA),
    "distribution_Median_DNA_Mbp": ("Median of event-level calibrated DNA values", "Mbp cell^-1",
                                    "median(event-level calibrated DNA)", *DRA),
    "distribution_Mean_DNA_Mbp": ("Mean of event-level calibrated DNA values", "Mbp cell^-1",
                                  "mean(event-level calibrated DNA)", *DRA),
    "distribution_CV_DNA_Mbp": (
        "Standard deviation divided by mean of event-level calibrated DNA", "ratio",
        "sample SD(event-level calibrated DNA) / mean(event-level calibrated DNA)", *DRA),
    "distribution_IQR_DNA_Mbp": ("Interquartile range of event-level calibrated DNA", "Mbp cell^-1",
                                 "Q75(event-level calibrated DNA) - Q25(event-level calibrated DNA)", *DRA),
    "distribution_P10_DNA_Mbp": ("10th percentile of event-level calibrated DNA", "Mbp cell^-1",
                                 "Q10(event-level calibrated DNA)", *DRA),
    "distribution_P90_DNA_Mbp": ("90th percentile of event-level calibrated DNA", "Mbp cell^-1",
                                 "Q90(event-level calibrated DNA)", *DRA),
    "distribution_Skewness_DNA_Mbp": (
        "Skewness of event-level calibrated DNA", "dimensionless",
        "scipy.stats.skew(event-level calibrated DNA, bias=True)", *DRA),
    "distribution_Kurtosis_DNA_Mbp": (
        "Kurtosis of event-level calibrated DNA", "dimensionless",
        "scipy.stats.kurtosis(event-level calibrated DNA, fisher=True, bias=True)", *DRA),
    "Fraction_CE1": (
        "Fraction of gated events below the geometric midpoint of fitted 1 CE and 2 CE fluorescence peaks",
        "fraction", "events below geometric midpoint(1 CE, 2 CE) / all gated DRAQ5 events", *DRA),
    "Fraction_CE4": (
        "Fraction of gated events between the geometric midpoints of fitted 2 CE/4 CE and 4 CE/8 CE fluorescence peaks",
        "fraction",
        "events between geometric midpoint(2 CE, 4 CE) and midpoint(4 CE, 8 CE) / all gated DRAQ5 events", *DRA),
    "Fraction_CE8": (
        "Fraction of gated events above the geometric midpoint of fitted 4 CE and 8 CE fluorescence peaks",
        "fraction", "events above geometric midpoint(4 CE, 8 CE) / all gated DRAQ5 events", *DRA),
    "growth_rate_cell_count_h_inv": (
        "Backward log growth rate from cell concentration (flask) or total cell count (reactor)", "h^-1",
        "ln(X at t / previous X) / (t - previous t), X = cell concentration times V (V = 1 for flasks or reactor volume at sampling)", *GRO),
    "growth_rate_OD600_h_inv": (
        "Backward log growth rate from OD600 (flask) or OD600 times volume (reactor)", "h^-1",
        "ln(X at t / previous X) / (t - previous t), X = OD600 times V (V = 1 for flasks or reactor volume at sampling)", *GRO),
    "plasmid_size_kbp": ("Plasmid length converted from base pairs", "kbp", "plasmid size [bp] / 1000",
                         "cohorts.py", "flask_cohort"),
    "trend_1h_OTR_slope": (
        "Slope of oxygen transfer rate over the preceding 1 h window", "mM h^-2",
        "OLS slope from scipy.stats.linregress(OTR versus time) for t - 1 h to t", *EXT),
    "trend_1h_CTR_slope": (
        "Slope of carbon dioxide transfer rate over the preceding 1 h window", "mM h^-2",
        "OLS slope from scipy.stats.linregress(CTR versus time) for t - 1 h to t", *EXT),
    "net_pH_control_rate": (
        "Net pH control addition rate", "mL mL^-1 h^-1",
        "(base volume added over last 1 h - acid volume added over last 1 h) / reactor volume at t", *EXT),
    "total_pH_control_intensity": (
        "Total pH control addition intensity", "mL mL^-1 h^-1",
        "(base volume added over last 1 h + acid volume added over last 1 h) / reactor volume at t", *EXT),
}
if set(DEFINITIONS) != set(table["column_name"]):
    raise RuntimeError("Definitions and model configuration list different features.")
for position, column in enumerate(["plain_definition", "unit", "formula", "source_file", "source_function"]):
    table[column] = table["column_name"].map({name: values[position] for name, values in DEFINITIONS.items()})


# %% 3. Export
ordered = ["family", "column_name", "plain_definition", "formula", "unit", "source_file", "source_function",
           "used_in_flask_model", "used_in_reactor_model"]
table = table[ordered]
table.to_csv(RESULTS.tables / "Table_S1_feature_definitions.csv", index=False)
table.to_excel(RESULTS.tables / "Table_S1_feature_definitions.xlsx", index=False)

report = (
    f"Table S1: {len(table)} V04 features ({int(table.used_in_flask_model.eq('yes').sum())} used by the flask model, "
    f"{int(table.used_in_reactor_model.eq('yes').sum())} by the reactor model).\n"
    "Source files are relative to Data_extraction/flowpcn. Growth rate sources are listed in flask, reactor order.\n"
    "scipy.stats.skew is called without bias=False, so it is the biased estimator (bias=True). scipy.stats.kurtosis is "
    "also called with its defaults, so it is the biased excess kurtosis (fisher=True). The OTR and CTR features use "
    "scipy.stats.linregress over the inclusive interval [t - 1 h, t]. The pH control features use the change in "
    "cumulative acid and base volumes over the same fixed 1 h interval, divided by reactor volume.\n"
    "The reactor model reads the four process features from reactor_master.xlsx.\n"
)
print(report)
