"""Grouped leave-one-cultivation-out GPR from a table of extracted features.

Input table: one row per sample with run_id, time_h, qpcr_pcn, plasmid_size_bp, offline_Cells_events_per_ml,
offline_OD600 and the 20 extracted features (output of 02_extract_features.py joined with the sample table).
Growth rates are calculated here (backward log ratio, first sample of a run = 0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from flowpcn.cohorts import flask_cohort, load_config
from flowpcn.gpr import add_intervals, grouped_gpr_predictions, metrics_by_window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path, help="CSV table of samples and features")
    parser.add_argument("--config", required=True, type=Path, help="JSON with feature lists and GPR settings")
    parser.add_argument("--output", required=True, type=Path, help="CSV for the out-of-fold predictions")
    args = parser.parse_args()
    config = load_config(args.config)
    cohort, _, features = flask_cohort(pd.read_csv(args.features), config)
    predictions, _ = grouped_gpr_predictions(
        cohort, features, target="target_pcn", group_column="group_id", model_settings=config["model"],
        metadata_columns=("sample_id", "time_h"))
    predictions = add_intervals(predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(metrics_by_window(predictions).to_string(index=False))


if __name__ == "__main__":
    main()
