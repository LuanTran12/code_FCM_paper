"""Paired held-out predictions of the GPR and EpICL for every validation of the paper (the rows of draft Table S3 a).

GPR: ML/01 to ML/04 (PCN target) and ML/18 F (extraction-yield target; the GPR of draft V4 S9, reproduced there).
EpICL: ML/18. Both models predict exactly the same samples in every row. The 95 % interval is lower_95 / upper_95:
GPR mean +- 1.96 SD, EpICL the quantiles of its (asymmetric) predictive law.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
TABLES = CODE_ROOT / "results/tables"
E18 = TABLES / "18_epicl_paper_models"
Z95 = 1.96
BIG = ["18460bp", "18460bp_DH5a"]
INDUCED = ["R2_Bioreactor4", "R3_Bioreactor4", "R4_Bioreactor4"]
COLUMNS = ["sample_id", "group_id", "time_h", "observed", "predicted", "prediction_std", "lower_95", "upper_95"]

# (key, section, label, shown in draft V4, unit)
ROWS = [
    ("flask_all", "Flask, PCN", "All constructs, 1 to 10 h", "S6 A", "PCN"),
    ("flask_early", "Flask, PCN", "All constructs, before 6 h", "S6 A", "PCN"),
    ("flask_late", "Flask, PCN", "All constructs, from 6 h", "S6 A", "PCN"),
    ("big_early", "Flask, PCN", "18.46 kbp, before 6 h", "Fig 5 A", "PCN"),
    ("big_late", "Flask, PCN", "18.46 kbp, from 6 h", "Fig 5 C", "PCN"),
    ("forward", "Flask, PCN", "Strain transfer, forward", "S7 A", "PCN"),
    ("reverse", "Flask, PCN", "Strain transfer, reverse", "S7 B", "PCN"),
    ("case_study", "Reactor, PCN", "Case study, R1 to R4", "Fig 6", "PCN"),
    ("all_runs", "Reactor, PCN", "All eight runs", "Table S3", "PCN"),
    ("without_r1", "Reactor, PCN", "R2 to R4, R1 not in training", "S8 E", "PCN"),
    ("yield_flask", "Extracted pDNA target", "Flask, 18.46 kbp", "S9 A", "Mbp per cell"),
    ("yield_reactor", "Extracted pDNA target", "Reactor, R1 to R4", "S9 B", "Mbp per cell"),
]


def _interval(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "lower_95" not in frame:
        frame["lower_95"] = frame["predicted"] - Z95 * frame["prediction_std"]
        frame["upper_95"] = frame["predicted"] + Z95 * frame["prediction_std"]
    return frame


def _case_study(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["group_id"].str.endswith("Bioreactor4") & frame["time_h"].between(2, 14)]


def load_validation_sets() -> pd.DataFrame:
    """Long table: one row per (validation, model, sample) with the columns of COLUMNS plus key/section/label."""
    g = {
        "flask": _interval(pd.read_csv(TABLES / "01_flask_gpr_loco/cultivation_holdout_predictions.csv")),
        "transfer": _interval(pd.read_csv(TABLES / "02_flask_strain_transfer/S7_transfer_predictions.csv")),
        "reactor": _interval(pd.read_csv(TABLES / "03_reactor_gpr_loo/cultivation_holdout_predictions.csv")
                             .query("feature_set == 'Full reactor'")),
        "all_runs": _interval(pd.read_csv(TABLES / "05_reactor_feature_analysis/S8_refit_predictions_all_runs.csv")
                              .query("scenario == 'Full model'")),
        "without_r1": _interval(pd.read_csv(TABLES / "04_reactor_without_control/predictions_without_R1_training.csv")),
    }
    e = {
        "flask": pd.read_csv(E18 / "flask_loco_predictions.csv"),
        "transfer": pd.read_csv(E18 / "flask_strain_transfer_predictions.csv"),
        "reactor": pd.read_csv(E18 / "reactor_loro_predictions.csv").query("feature_set == 'Full reactor'"),
        "all_runs": pd.read_csv(E18 / "S8_refit_predictions_all_runs.csv").query("scenario == 'Full model'"),
        "without_r1": pd.read_csv(E18 / "reactor_without_R1_predictions.csv"),
    }
    yields = pd.read_csv(E18 / "yield_target_predictions.csv")
    selections = {
        "flask_all": lambda t: t["flask"],
        "flask_early": lambda t: t["flask"].loc[t["flask"]["time_h"].lt(6)],
        "flask_late": lambda t: t["flask"].loc[t["flask"]["time_h"].ge(6)],
        "big_early": lambda t: t["flask"].loc[t["flask"]["construct_id"].isin(BIG) & t["flask"]["time_h"].lt(6)],
        "big_late": lambda t: t["flask"].loc[t["flask"]["construct_id"].isin(BIG) & t["flask"]["time_h"].ge(6)],
        "forward": lambda t: t["transfer"].loc[t["transfer"]["scenario"].eq("Forward")],
        "reverse": lambda t: t["transfer"].loc[t["transfer"]["scenario"].eq("Reverse")],
        "case_study": lambda t: _case_study(t["reactor"]),
        "all_runs": lambda t: t["all_runs"],
        "without_r1": lambda t: t["without_r1"],
    }
    parts = []
    for key, section, label, shown_in, unit in ROWS:
        for model, tables in (("GPR", g), ("EpICL", e)):
            if key.startswith("yield"):
                domain = "flask" if key == "yield_flask" else "reactor"
                rows = yields.loc[yields["model"].eq(model) & yields["domain"].eq(domain) & yields["displayed"]]
            else:
                rows = selections[key](tables)
            parts.append(rows[COLUMNS].assign(key=key, section=section, label=label, shown_in=shown_in, unit=unit,
                                              model=model))
    data = pd.concat(parts, ignore_index=True)
    sizes = data.groupby(["key", "model"])["sample_id"].apply(frozenset).unstack()
    if not (sizes["GPR"] == sizes["EpICL"]).all():
        raise AssertionError("GPR and EpICL rows of a validation differ in their samples.")
    return data
