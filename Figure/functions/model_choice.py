"""Model switch of the ML figure scripts: python Figure/<script>.py [--model gpr|epicl]   (default: gpr).

gpr   = the GPR results of ML/01 to ML/06 (ML/run_all.py);
epicl = ML/18_epicl_paper_models.py: EpICL on the same samples, features and held-out groups.
Every prediction table carries the 95 % prediction interval as lower_95 / upper_95: GPR = mean +- 1.96 SD
(flowpcn.gpr), EpICL = the 2.5 % and 97.5 % quantiles of its predictive law (a warped Student-t, so the interval is
not symmetric about the prediction). EpICL figures are written to results/{figures,tables}/<script>_EpICL/ with
file stem <script>_EpICL; the GPR outputs keep their original names.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
TABLES = CODE_ROOT / "results/tables"
EPICL_TABLES = TABLES / "18_epicl_paper_models"
Z95 = 1.96
LABELS = {"gpr": "GPR", "epicl": "EpICL"}
SOURCES = {
    "gpr": {
        "flask_loco": TABLES / "01_flask_gpr_loco/cultivation_holdout_predictions.csv",
        "strain_transfer": TABLES / "02_flask_strain_transfer/S7_transfer_predictions.csv",
        "reactor_figure": TABLES / "03_reactor_gpr_loo/two_panel_figure_data.csv",
        "s8_folder": TABLES / "05_reactor_feature_analysis",
        "yield": TABLES / "06_extraction_target_gpr/complete_cultivation_holdout_predictions.csv",
    },
    "epicl": {
        "flask_loco": EPICL_TABLES / "flask_loco_predictions.csv",
        "strain_transfer": EPICL_TABLES / "flask_strain_transfer_predictions.csv",
        "reactor_figure": EPICL_TABLES / "reactor_figure_data.csv",
        "s8_folder": EPICL_TABLES,
        "yield": EPICL_TABLES / "yield_target_predictions.csv",
    },
}
PRODUCER = {"gpr": "ML/run_all.py", "epicl": "ML/18_epicl_paper_models.py (env fcm_epicl)"}


def selected_model() -> str:
    """The --model argument (unknown arguments, e.g. those of an interactive kernel, are ignored)."""
    parser = argparse.ArgumentParser(description="Draw the figure from the GPR or the EpICL predictions.")
    parser.add_argument("--model", choices=sorted(LABELS), default="gpr")
    return parser.parse_known_args()[0].model


def output_stem(stem: str, model: str) -> str:
    return stem if model == "gpr" else f"{stem}_EpICL"


def source(model: str, key: str) -> Path:
    path = SOURCES[model][key]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run {PRODUCER[model]} first.")
    return path


def with_interval(frame: pd.DataFrame) -> pd.DataFrame:
    """lower_95 / upper_95 = predicted +- 1.96 SD for tables that have no interval columns (the GPR tables)."""
    frame = frame.copy()
    if "lower_95" not in frame or "upper_95" not in frame:
        frame["lower_95"] = frame["predicted"] - Z95 * frame["prediction_std"]
        frame["upper_95"] = frame["predicted"] + Z95 * frame["prediction_std"]
    return frame
