"""Flask GPR V04.1 strain transfer (Supplementary S7). Feeds Figure S7 and Table S2.

Same model, features (23, config gpr.json) and seed as 01_flask_gpr_loco.py. Train on all
constructs except the held out 18.46 kbp construct, predict that construct:
  Forward: held out 18460bp,      training includes 18460bp_DH5a
  Reverse: held out 18460bp_DH5a, training includes 18460bp
Hold out is by construct, so all cultivations of the held out construct are excluded from training.
Growth rates: V04.1 backward log ratios on nominal time_h (same cohort as the LOCO model).
Outputs: results/{tables}/02_flask_strain_transfer/.
"""

# %% 1. Imports, frozen settings and paths
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask
from functions.mlgpr_v04_1 import load_flask_v04_1_cohort
from functions.strain_transfer import fit_transfer_scenario

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
META = ("sample_id", "time_h", "construct_id", "time_window")
TRANSFER = (("Forward", "18460bp"), ("Reverse", "18460bp_DH5a"))   # (scenario, held out construct)


# %% 2. Data selection: the 210 sample V04.1 cohort
data, audit, FEATURES = load_flask_v04_1_cohort(load_flask(), CONFIG)
assert len(data) == 210 and len(FEATURES) == 23


# %% 3. Splitting and fitting: one model per direction
frames, records = [], []
for direction, held_out in TRANSFER:
    test = data.loc[data["construct_id"].eq(held_out)]
    train = data.loc[~data["construct_id"].eq(held_out)]
    assert len(test) > 0 and set(train["group_id"]).isdisjoint(test["group_id"])
    predicted, record, _model = fit_transfer_scenario(
        train, test, FEATURES, target="target_pcn", model_settings=CONFIG["model"],
        scenario=direction, metadata_columns=META)
    frames.append(predicted)
    records.append(record)
transfer = pd.concat(frames, ignore_index=True)


# %% 4. Evaluation
def window_metrics(table, label):
    rows = []
    for window, part in [("all", table)] + list(table.groupby("time_window")):
        error = part["predicted"] - part["observed"]
        rows.append({"model": label, "window": window, "n": len(part),
                     "pearson_r": float(np.corrcoef(part["observed"], part["predicted"])[0, 1]),
                     "mae": float(error.abs().mean()), "rmse": float(np.sqrt((error ** 2).mean())),
                     "bias": float(error.mean())})
    return rows

statistics = pd.DataFrame([row for direction, _ in TRANSFER
                           for row in window_metrics(transfer.loc[transfer["scenario"].eq(direction)],
                                                     f"Transfer {direction}")])
print(statistics.round(3).to_string(index=False))


# %% 5. Export
transfer.to_csv(RESULTS.tables / "S7_transfer_predictions.csv", index=False)
statistics.to_csv(RESULTS.tables / "S7_transfer_statistics.csv", index=False)
report = f"""Flask GPR V04.1 strain transfer (S7)
Input: flask/flask_master.xlsx (released), seed {CONFIG['model']['seed']}.
{statistics.round(4).to_string(index=False)}
"""
