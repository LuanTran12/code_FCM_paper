"""Figure 6: reactor model prediction of the plasmid copy number for Bioreactor 4 (runs R1 to R4, 2 to 14 h, n = 52).

Usage: python Figure/Figure_6.py [--model gpr|epicl]   (default gpr; see functions/model_choice.py). EpICL predictions:
ML/18_epicl_paper_models.py (reactor_figure_data.csv, same runs, features and held-out groups); EpICL draws its own
(asymmetric) 95 % interval instead of predicted +- 1.96 SD.

Data (released): reactor/reactor_master.xlsx via common.release_data.load_reactor() (observed qPCR PCN `qpcr_pcn`;
the qPCR bars are qpcr_pcn +- 1 SD of the replicate PCN, qpcr/qpcr_replicate_summary.csv, ddof = 1, not clipped) and the leave one cultivation out GPR
predictions of ML/03_reactor_gpr_loo.py (results/tables/03_reactor_gpr_loo/two_panel_figure_data.csv, feature set
"Full reactor"), joined to the master by sample_id.
Error bars: vertical light grey bars = 95 % prediction interval of the GPR (predicted +- 1.96 x
predictive SD); horizontal dark grey bars = qpcr_pcn +- 1 SD of the replicate PCN. Displayed:
Pearson r, MAE [PCN] and n of the plotted samples. Display (f6_figure6.apply_figure6_display): 85 mm x 100 mm,
x 0 to 350 and y -40 to 310 PCN, axes crossing at the origin, light GPR intervals; GPR interval tails below -40 PCN are
clipped by the plotting window (counted in Figure6_display_audit.csv). No model is trained and no random numbers are used.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import attach_reactor_observations, CONFIG, ResultDirectories, load_reactor, qpcr_sd_bounds  # noqa: E402
from final_publication import apply_publication_config, save_figure_triplet  # noqa: E402
from f6_figure6 import FIGURE6_XLIM, FIGURE6_YLIM, apply_figure6_display, plot_figure6  # noqa: E402
from model_choice import LABELS, output_stem, selected_model, source, with_interval  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
MODEL = selected_model()
LABEL = LABELS[MODEL]
STEM = output_stem(Path(__file__).stem, MODEL)
RESULTS = ResultDirectories.for_analysis(STEM)

CAMPAIGN = "Bioreactor4"
FEATURE_SET = "Full reactor"
PREDICTIONS = source(MODEL, "reactor_figure")
MASTER_COLUMNS = ["qpcr_pcn", "qpcr_sample_dct_sd"]


# %% 2. Load the reactor master (observed values) and the model predictions
reactor = load_reactor()
predictions = with_interval(pd.read_csv(PREDICTIONS))
predictions = predictions.loc[predictions["feature_set"].eq(FEATURE_SET)
                              & predictions["group_id"].str.endswith("_" + CAMPAIGN)].copy()
if len(predictions) != 52 or predictions.duplicated(["group_id", "time_h"]).any():
    raise RuntimeError(f"Expected 52 unique Bioreactor 4 predictions, found {len(predictions)}.")


# %% 3. Attach observed PCN and replicate SD by sample ID
fig6 = attach_reactor_observations(
    predictions.rename(columns={"observed": "observed_in_prediction_table"}), reactor, "qpcr_sample_dct_sd")
fig6["observed"] = fig6["qpcr_pcn"]
bars = qpcr_sd_bounds(fig6["sample_id"], fig6["qpcr_pcn"])
fig6["qpcr_lower"], fig6["qpcr_upper"] = bars["lower"].to_numpy(), bars["upper"].to_numpy()
fig6["qpcr_replicate_sd"] = bars["sd"].to_numpy()
observed_difference = float((fig6["observed"] - fig6["observed_in_prediction_table"]).abs().max())
fig6 = fig6[["sample_id", "group_id", "experiment", "time_h", "feature_set",
             "observed", "predicted", "prediction_std", "lower_95", "upper_95", *MASTER_COLUMNS, "qpcr_lower", "qpcr_upper", "qpcr_replicate_sd",
             "observed_in_prediction_table"]]
fig6 = fig6.sort_values(["group_id", "time_h"]).reset_index(drop=True)
if not fig6["observed"].between(fig6["qpcr_lower"], fig6["qpcr_upper"]).all():
    raise RuntimeError("A central qPCR PCN lies outside its qPCR bar.")


# %% 4. Plot predictions, apply the final display settings and save
figure, axis, legend, metrics, _ = plot_figure6(fig6, keep_qpcr_bars=True, model_label=LABEL)
apply_figure6_display(figure, axis)
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)


# %% 5. Display audit: no plotted mean or qPCR range outside the axes; count clipped model interval tails
(x_min, x_max), (y_min, y_max) = FIGURE6_XLIM, FIGURE6_YLIM
interval_lower, interval_upper = fig6["lower_95"], fig6["upper_95"]  # GPR: predicted -/+ 1.96 SD
display_audit = {
    "n": len(fig6), "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max,
    "means_outside_axes": int((fig6["observed"].lt(x_min) | fig6["observed"].gt(x_max)
                               | fig6["predicted"].lt(y_min) | fig6["predicted"].gt(y_max)).sum()),
    "qpcr_bar_ends_below_x_min": int(fig6["qpcr_lower"].lt(x_min).sum()),
    "qpcr_bar_ends_above_x_max": int(fig6["qpcr_upper"].gt(x_max).sum()),
    f"{MODEL}_interval_lower_tails_clipped": int(interval_lower.lt(y_min).sum()),
    f"{MODEL}_interval_upper_tails_clipped": int(interval_upper.gt(y_max).sum()),
}
if display_audit["means_outside_axes"]:
    raise RuntimeError(f"A plotted mean lies outside the axes: {display_audit}")
# Bar ends outside the axes are counted in the audit table, not clipped or removed from the data.


# %% 6. Export exact plotted data, displayed statistics and the display audit
fig6.to_csv(RESULTS.tables / "Figure6_exact_plotted_data.csv", index=False)
pd.DataFrame([metrics]).to_csv(RESULTS.tables / "Figure6_statistics.csv", index=False)
pd.DataFrame([display_audit]).to_csv(RESULTS.tables / "Figure6_display_audit.csv", index=False)


# %% 7. Report
report = f"""Figure 6 ({LABEL}) from the released reactor master and the held out predictions

Inputs: reactor/reactor_master.xlsx (Bioreactor 4; observed PCN = qpcr_pcn, bars = qpcr_pcn +- SD of the replicate PCN from qpcr/qpcr_replicate_summary.csv);
{PREDICTIONS.relative_to(CODE_ROOT).as_posix()} (feature set {FEATURE_SET}, {len(predictions)} rows), joined on sample_id.
Max abs difference master PCN versus the observed column of the ML table: {observed_difference:.3g}
Displayed: r = {metrics['pearson_r']:.3f}, MAE = {metrics['mae']:.1f}, n = {metrics['n']}
Full precision: r {metrics['pearson_r']:.15f}, MAE {metrics['mae']:.15f}
Display: x {x_min} to {x_max}, y {y_min} to {y_max} PCN; {LABEL} lower interval tails clipped: {display_audit[f'{MODEL}_interval_lower_tails_clipped']}, upper: {display_audit[f'{MODEL}_interval_upper_tails_clipped']}
No model trained, no random numbers.
"""
print(report)
