"""Write tests/expected/paper_metrics.json from the prediction tables of a complete pipeline run.

Usage: python tests/tools/make_expected.py [RESULTS_DIR]   (default: results/ of the repository)
GPR: ML/01 (flask) and ML/03 (reactor, "Full reactor"); EpICL: ML/18 (flask LOCO, reactor LORO "Full reactor").
Re-run only after a deliberate change of the models or data, and record why in the commit message.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
OUT = CODE_ROOT / "tests" / "expected" / "paper_metrics.json"
SOURCES = {
    "gpr": {"flask": ("01_flask_gpr_loco/cultivation_holdout_predictions.csv", None),
            "reactor": ("03_reactor_gpr_loo/cultivation_holdout_predictions.csv", "Full reactor")},
    "epicl": {"flask": ("18_epicl_paper_models/flask_loco_predictions.csv", None),
              "reactor": ("18_epicl_paper_models/reactor_loro_predictions.csv", "Full reactor")},
}


def summary(frame: pd.DataFrame) -> dict:
    y, p = frame["observed"].to_numpy(float), frame["predicted"].to_numpy(float)
    return {"n": int(len(frame)), "pearson_r": float(np.corrcoef(y, p)[0, 1]),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "mae": float(np.mean(np.abs(p - y))),
            "bias": float(np.mean(p - y))}


def main(results: Path) -> None:
    expected = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for model, domains in SOURCES.items():
        block = {}
        for domain, (table, feature_set) in domains.items():
            path = results / "tables" / table
            if not path.exists():
                print(f"skip {model} {domain}: {path} missing")
                block = None
                break
            frame = pd.read_csv(path)
            if feature_set is not None:
                frame = frame.loc[frame["feature_set"].eq(feature_set)]
            block[f"{domain}_all"] = {**summary(frame), "source": f"results/tables/{table}"}
            if domain == "reactor":
                shown = frame.loc[frame["group_id"].str.endswith("Bioreactor4") & frame["time_h"].between(2, 14)]
                block["reactor_figure6"] = {**summary(shown), "source": f"results/tables/{table} (Bioreactor4, 2-14 h)"}
        if block is not None:
            expected[model] = {**block, "written": date.today().isoformat()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CODE_ROOT / "results")
