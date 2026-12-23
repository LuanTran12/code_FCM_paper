"""Figure 5: model predictions (A, C) and intuitive data processing association (B, D) for the 18.46 kbp plasmid, before and from 6 h.

Usage: python Figure/Figure_5.py [--model gpr|epicl]   (default gpr; see functions/model_choice.py).
Data (released): flask/flask_master.xlsx via common.release_data.load_flask() and the held out
(leave one cultivation out) predictions of ML/01_flask_gpr_loco.py (GPR, results/tables/01_flask_gpr_loco/
cultivation_holdout_predictions.csv) or ML/18_epicl_paper_models.py (EpICL, flask_loco_predictions.csv), joined by
sample_id. EpICL draws its own (asymmetric) 95 % interval instead of predicted +- 1.96 SD.
Cohort: the 70 samples of the constructs 18460bp (BL21-derived) and 18460bp_DH5a (7 cultivations), split at
time_h = 6 h (35 samples before 6 h, 35 from 6 h). Observed PCN is a master column; the qPCR bars are qpcr_pcn +- 1 SD
of the PCN of the replicate wells (qpcr/qpcr_replicate_summary.csv, ddof = 1, not clipped); qPCR derived pDNA [Mbp chromosome equivalent^-1] =
qpcr_pcn x plasmid size [kbp] / 1000, the same factor applies to the SD. FCM excess pDNA is the master column
FCM_excess_pDNA_Mbp_per_cell.
Error bars: vertical light grey bars = 95 % prediction interval of the GPR (predicted +- 1.96 x predictive
SD); horizontal dark grey bars = qpcr_pcn +- 1 SD of the replicate PCN. The black line and grey
band in B and D are the own ordinary least squares fit of the figure (refitted here, statsmodels OLS) and its 95 %
prediction interval for an individual observation. Axis ranges follow a rule in f5_errorbar_figures._axis_ranges.
No model is trained and no random numbers are used.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_flask, qpcr_sd_bounds  # noqa: E402
from final_publication import apply_publication_config, ordinary_ols_prediction, save_figure_triplet  # noqa: E402
from f3_flask_cohort import model_feature_columns, prepare_flask_figure_cohort, qpcr_pdna_mbp_per_ce  # noqa: E402
from f5_errorbar_figures import plot_figure5, window_statistics  # noqa: E402
from model_choice import LABELS, output_stem, selected_model, source, with_interval  # noqa: E402

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
MODEL_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
MODEL = selected_model()
LABEL = LABELS[MODEL]
STEM = output_stem(Path(__file__).stem, MODEL)
RESULTS = ResultDirectories.for_analysis(STEM)

LOCO_PREDICTIONS = source(MODEL, "flask_loco")

CONSTRUCTS = ["18460bp", "18460bp_DH5a"]
SPLIT_H = 6
# Drawing order: GPR panels list DH5alpha first, intuitive data processing panels the BL21-derived strain first; then replicate, time_h.
GPR_ORDER = ["18460bp_DH5a", "18460bp"]
WHITE_ORDER = ["18460bp", "18460bp_DH5a"]


# %% 2. Load the flask master, select the 70 sample cohort and join the held out GPR predictions
flask = load_flask()
cohort = prepare_flask_figure_cohort(flask, model_feature_columns(MODEL_CONFIG))
loco = with_interval(pd.read_csv(LOCO_PREDICTIONS))
cohort = cohort.merge(loco[["sample_id", "observed", "predicted", "prediction_std", "lower_95", "upper_95"]].rename(
    columns={"observed": "observed_in_ml_table"}), on="sample_id", how="left", validate="one_to_one")
if cohort["predicted"].isna().any():
    raise RuntimeError(f"A cohort sample has no held out {LABEL} prediction in the ML output.")
observed_difference = float((cohort["observed_in_ml_table"] - cohort["qpcr_pcn"]).abs().max())
fig5 = cohort.loc[cohort["construct_id"].isin(CONSTRUCTS)].copy()
if len(fig5) != 70 or fig5["group_id"].nunique() != 7:
    raise RuntimeError("Figure 5 requires 70 samples from 7 cultivations.")


# %% 3. Build the GPR and intuitive data processing views (split on time_h)
gpr = fig5[["sample_id", "group_id", "construct_id", "biological_replicate", "time_h"]].copy()
gpr["time_window"] = np.where(fig5["time_h"].lt(SPLIT_H), "before 6 h", "from 6 h")
gpr["target_pcn"] = fig5["qpcr_pcn"]
pcn_bars = qpcr_sd_bounds(fig5["sample_id"], fig5["qpcr_pcn"])  # qpcr_pcn -/+ SD of the replicate PCN
gpr["qpcr_lower"] = pcn_bars["lower"].to_numpy()
gpr["qpcr_upper"] = pcn_bars["upper"].to_numpy()
gpr["observed"] = fig5["qpcr_pcn"]
gpr["predicted"] = fig5["predicted"]
gpr["prediction_std"] = fig5["prediction_std"]
gpr["prediction_95_low"] = fig5["lower_95"]    # GPR: predicted - 1.96 SD; EpICL: 2.5 % quantile
gpr["prediction_95_high"] = fig5["upper_95"]   # GPR: predicted + 1.96 SD; EpICL: 97.5 % quantile

white = fig5[["sample_id", "group_id", "construct_id", "biological_replicate", "time_h"]].copy()
white["target_pcn"] = fig5["qpcr_pcn"]
white["qpcr_lower"] = pcn_bars["lower"].to_numpy()
white["qpcr_upper"] = pcn_bars["upper"].to_numpy()
kbp = fig5["plasmid_size_kbp"]
white["qpcr_pdna_mbp_per_ce"] = qpcr_pdna_mbp_per_ce(white["target_pcn"], kbp)
white["qpcr_pdna_lower_mbp_per_ce"] = qpcr_pdna_mbp_per_ce(white["qpcr_lower"], kbp)
white["qpcr_pdna_upper_mbp_per_ce"] = qpcr_pdna_mbp_per_ce(white["qpcr_upper"], kbp)
white["FCM_excess_pDNA_Mbp_per_cell"] = fig5["FCM_excess_pDNA_Mbp_per_cell"]


def ordered(table, construct_order):
    rank = table["construct_id"].map({c: i for i, c in enumerate(construct_order)})
    return (table.assign(_rank=rank).sort_values(["_rank", "biological_replicate", "time_h"])
            .drop(columns="_rank").reset_index(drop=True))


panels = {
    "A": ordered(gpr.loc[gpr["time_h"].lt(SPLIT_H)], GPR_ORDER),
    "B": ordered(white.loc[white["time_h"].lt(SPLIT_H)], WHITE_ORDER),
    "C": ordered(gpr.loc[gpr["time_h"].ge(SPLIT_H)], GPR_ORDER),
    "D": ordered(white.loc[white["time_h"].ge(SPLIT_H)], WHITE_ORDER),
}
if [len(table) for table in panels.values()] != [35, 35, 35, 35]:
    raise RuntimeError("Each Figure 5 panel must contain 35 samples.")


# %% 4. Displayed statistics and the intuitive data processing OLS fits (refitted per window)
statistics = pd.DataFrame([
    {"window": "before_6h", "panel_type": LABEL, **window_statistics(panels["A"], "observed", "predicted", True)},
    {"window": "before_6h", "panel_type": "intuitive",
     **window_statistics(panels["B"], "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell", False)},
    {"window": "from_6h", "panel_type": LABEL, **window_statistics(panels["C"], "observed", "predicted", True)},
    {"window": "from_6h", "panel_type": "intuitive",
     **window_statistics(panels["D"], "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell", False)},
])
BAND = ["qpcr_pdna_mbp_per_ce", "fitted", "prediction_interval_lower", "prediction_interval_upper"]
early_model, early_band = ordinary_ols_prediction(panels["B"], "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell")
late_model, late_band = ordinary_ols_prediction(panels["D"], "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell")
early_prediction, late_prediction = early_band[BAND].copy(), late_band[BAND].copy()
for band in (early_prediction, late_prediction):
    band["prediction_interval_half_width"] = (band["prediction_interval_upper"] - band["prediction_interval_lower"]) / 2
ols_fits = pd.DataFrame([
    {"window": window, "n": int(model.nobs), "slope": float(model.params[1]),
     "intercept": float(model.params[0]), "r2": float(model.rsquared)}
    for window, model in (("before_6h", early_model), ("from_6h", late_model))])


# %% 5. Render the figure and save
figure, axes, legend, axis_ranges = plot_figure5(
    panels["A"], panels["B"], panels["C"], panels["D"], early_prediction, late_prediction,
    statistics, PUBLICATION, keep_qpcr_bars=True, model_label=LABEL,
)
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)


# %% 6. Export exact plotted data, statistics, OLS fits and bands
for panel, table in panels.items():
    table.to_csv(RESULTS.tables / f"Figure5_panel_{panel}_exact_plotted_data.csv", index=False)
early_prediction.to_csv(RESULTS.tables / "Figure5_panel_B_OLS_prediction.csv", index=False)
late_prediction.to_csv(RESULTS.tables / "Figure5_panel_D_OLS_prediction.csv", index=False)
statistics.to_csv(RESULTS.tables / "Figure5_displayed_statistics.csv", index=False)
ols_fits.to_csv(RESULTS.tables / "Figure5_OLS_fits.csv", index=False)
axis_ranges.to_csv(RESULTS.tables / "Figure5_axis_ranges.csv", index=False)


# %% 7. Report
report = f"""Figure 5 ({LABEL}) from the released flask master and the held out predictions

Inputs: flask/flask_master.xlsx; {LOCO_PREDICTIONS.relative_to(CODE_ROOT).as_posix()}
Cohort: constructs {', '.join(CONSTRUCTS)}, {len(fig5)} samples, {fig5['group_id'].nunique()} cultivations;
before 6 h n = {len(panels['A'])}, from 6 h n = {len(panels['C'])}.
Max abs difference master qPCR PCN versus the observed column of the ML table: {observed_difference:.3g}
Displayed statistics ({LABEL} panels: r, n, MAE [PCN]; intuitive data processing panels: r, n):
{statistics.to_string(index=False)}
intuitive data processing OLS fits (refitted):
{ols_fits.to_string(index=False)}
Axis ranges (rule in f5_errorbar_figures._axis_ranges):
{axis_ranges.to_string(index=False)}
No model trained, no random numbers.
"""
print(report)
