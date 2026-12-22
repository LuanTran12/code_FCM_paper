"""Data paths, input checks and output directories for the manuscript scripts.

Set FCM_RELEASE_DIR to override the default location of raw_data_FCM_paper beside the code folder.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "Data_extraction"))  # makes the flowpcn package importable without installing it
RELEASE_ROOT = Path(os.environ.get("FCM_RELEASE_DIR", CODE_ROOT.parent / "raw_data_FCM_paper")).resolve()
CONFIG = CODE_ROOT / "config"
FLASK_ROWS, REACTOR_ROWS, CALIBRATION_ROWS = 260, 159, 58


@dataclass
class ResultDirectories:
    """Output folders of one script: results/{figures,models,tables}/<analysis_name>/."""

    figures: Path
    models: Path
    tables: Path

    @classmethod
    def for_analysis(cls, analysis_name: str, root: Path = CODE_ROOT) -> "ResultDirectories":
        base = Path(root) / "results"
        result = cls(*(base / kind / analysis_name for kind in ("figures", "models", "tables")))
        for path in (result.figures, result.models, result.tables):
            path.mkdir(parents=True, exist_ok=True)
        return result


def release_file(*parts: str) -> Path:
    """Path of a file in the release folder; raises a clear error if the release folder is missing."""
    path = RELEASE_ROOT.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put raw_data_FCM_paper next to code_FCM_paper "
                                "or set FCM_RELEASE_DIR.")
    return path


def fcs_file(*parts: str) -> Path:
    """Path of an FCS file below raw_data_FCM_paper/fcs/."""
    return release_file("fcs", *parts)


def load_calibration() -> pd.DataFrame:
    """Calibration master (58 profiles): CE1/2/4/8 DNA content [Mbp] and DRAQ5 peak medians [au]."""
    table = pd.read_excel(release_file("calibration", "calibration_master.xlsx"), sheet_name="data")
    if len(table) != CALIBRATION_ROWS:
        raise RuntimeError(f"Expected {CALIBRATION_ROWS} calibration profiles, found {len(table)}.")
    return table


def load_reactor() -> pd.DataFrame:
    """Reactor master (159 rows, Bioreactor 2 and 4) exactly as released (process conditions of some runs and of
    Bioreactor 4 R1 from 24 h are not part of it)."""
    table = pd.read_excel(release_file("reactor", "reactor_master.xlsx"), sheet_name="data")
    if len(table) != REACTOR_ROWS or table["sample_id"].isna().any() or not table["sample_id"].is_unique:
        raise RuntimeError(f"Expected {REACTOR_ROWS} uniquely identified reactor rows.")
    return table


def load_flask() -> pd.DataFrame:
    """Read the 260 flask samples with the column names of the released master."""
    table = pd.read_excel(release_file("flask", "flask_master.xlsx"), sheet_name="data")
    if len(table) != FLASK_ROWS or table["sample_id"].isna().any() or not table["sample_id"].is_unique:
        raise RuntimeError(f"Expected {FLASK_ROWS} uniquely identified flask rows.")
    return table


def attach_reactor_observations(predictions: pd.DataFrame, reactor: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """Attach measurements by sample ID and verify the run and time of every prediction."""
    observations = reactor[["sample_id", "run_id", "time_h", "experiment", "qpcr_pcn", *columns]]
    joined = predictions.merge(observations, on="sample_id", how="left", validate="many_to_one",
                               suffixes=("", "_master"))
    if joined["qpcr_pcn"].isna().any():
        raise ValueError("A predicted sample has no reactor qPCR observation.")
    if not (joined["group_id"].eq(joined["run_id"]) & joined["time_h"].eq(joined["time_h_master"])).all():
        raise ValueError("Prediction run or time differs from the reactor master.")
    return joined.drop(columns="time_h_master")


def load_qpcr_replicate_summary() -> pd.DataFrame:
    """Replicate summary of the qPCR samples (qpcr/qpcr_replicate_summary.csv), indexed by sample_id.

    PCN and its SD are expressed in plasmid copies per chromosome equivalent.
    Columns: n_replicates, qpcr_pcn (master value, 2^-mean(ddCt)), mean_replicate_pcn and sd_replicate_pcn
    (SD of the PCN of the replicate wells, ddof = 1). The qPCR error bars of the figures are qpcr_pcn +- sd_replicate_pcn.
    """
    table = pd.read_csv(release_file("qpcr", "qpcr_replicate_summary.csv"))
    if table["sample_id"].isna().any() or not table["sample_id"].is_unique:
        raise RuntimeError("qpcr_replicate_summary.csv requires unique, nonempty sample IDs.")
    return table.set_index("sample_id")


def qpcr_sd_bounds(sample_ids, points, factor=1.0) -> pd.DataFrame:
    """qPCR bar ends point -/+ SD of the replicate PCN per sample (times ``factor`` on the plasmid DNA scale).

    ``points`` must equal the qpcr_pcn of the summary (relative tolerance 1e-9); nothing is clipped.
    Returns the columns sd, lower and upper in the order of ``sample_ids``.
    """
    summary = load_qpcr_replicate_summary()
    ids = pd.Series(list(sample_ids))
    missing = sorted(set(ids) - set(summary.index))
    if missing:
        raise KeyError(f"No qPCR replicate summary for {missing}")
    point = np.asarray(points, dtype=float)
    if not np.allclose(point, ids.map(summary["qpcr_pcn"]).to_numpy(float), rtol=1e-9, atol=0):
        raise ValueError("Point values differ from qpcr_pcn of the replicate summary.")
    sd = ids.map(summary["sd_replicate_pcn"]).to_numpy(float)
    factor = np.asarray(factor, dtype=float)
    return pd.DataFrame({"sd": sd * factor, "lower": (point - sd) * factor, "upper": (point + sd) * factor})
