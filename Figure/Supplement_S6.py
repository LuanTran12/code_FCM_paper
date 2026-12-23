"""Supplementary S6: model predictions (A) and qPCR derived pDNA versus FCM excess pDNA (B) for all flask constructs.

Usage: python Figure/Supplement_S6.py [--model gpr|epicl]   (default gpr; see functions/model_choice.py). EpICL
predictions: ML/18_epicl_paper_models.py (flask_loco_predictions.csv, same cultivations held out); EpICL draws its own
(asymmetric) 95 % interval instead of predicted +- 1.96 SD.

Data (released): flask/flask_master.xlsx via common.release_data.load_flask() and the held out
(leave one cultivation out) GPR predictions of ML/01_flask_gpr_loco.py (results/tables/01_flask_gpr_loco/
cultivation_holdout_predictions.csv, joined by sample_id).
Cohort: 210 plasmid bearing samples with qPCR and all model feature columns (21 cultivations). Open symbols: before
6 h, filled symbols: from 6 h (split on time_h). Observed PCN is a master column and the qPCR bars (horizontal) are qpcr_pcn +-
1 SD of the replicate PCN (qpcr/qpcr_replicate_summary.csv, ddof = 1, not clipped); qPCR derived pDNA [Mbp chromosome equivalent^-1] = qpcr_pcn x plasmid size [bp] / 1e6 (the
same factor for the SD). Vertical grey bars in A: 95 % prediction interval of the GPR (predicted +- 1.96 x
predictive SD). The OLS line and its 95 % prediction interval for an individual observation in B (all samples) are
the own regression of the figure. Observations of one cultivation are not independent, so r is descriptive.
No model is trained and no random numbers are used.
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

from common.release_data import CONFIG, ResultDirectories, load_flask, qpcr_sd_bounds  # noqa: E402
from final_publication import apply_publication_config, save_figure_triplet  # noqa: E402
from s6_time_split import add_qpcr_sd, append_sd_legend, plot_flask_gpr_intuitive_split  # noqa: E402
from model_choice import LABELS, output_stem, selected_model, source, with_interval  # noqa: E402
from f3_flask_cohort import (  # noqa: E402
    CONSTRUCT_COLORS, CONSTRUCT_LABELS, CONSTRUCT_ORDER, model_feature_columns, prepare_flask_figure_cohort,
)

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
MODEL_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
MODEL = selected_model()
LABEL = LABELS[MODEL]
STEM = output_stem(Path(__file__).stem, MODEL)
RESULTS = ResultDirectories.for_analysis(STEM)

LOCO_PREDICTIONS = source(MODEL, "flask_loco")


# %% 2. Load the flask master, select the 210 sample cohort and join the held out model predictions
flask = load_flask()
cohort = prepare_flask_figure_cohort(flask, model_feature_columns(MODEL_CONFIG))
loco = with_interval(pd.read_csv(LOCO_PREDICTIONS))
cohort = cohort.merge(loco[["sample_id", "observed", "predicted", "prediction_std", "lower_95", "upper_95"]].rename(
    columns={"observed": "observed_in_ml_table"}), on="sample_id", how="left", validate="one_to_one")
if cohort["predicted"].isna().any():
    raise RuntimeError(f"A cohort sample has no held out {LABEL} prediction in the ML output.")
observed_difference = float((cohort["observed_in_ml_table"] - cohort["qpcr_pcn"]).abs().max())
pcn_bars = qpcr_sd_bounds(cohort["sample_id"], cohort["qpcr_pcn"])  # qpcr_pcn -/+ SD of the replicate PCN
cohort["qpcr_lower"], cohort["qpcr_upper"] = pcn_bars["lower"].to_numpy(), pcn_bars["upper"].to_numpy()
cohort["qpcr_pdna_lower_mbp_per_ce"] = cohort["qpcr_lower"] * cohort["plasmid_size_bp"] / 1e6
cohort["qpcr_pdna_upper_mbp_per_ce"] = cohort["qpcr_upper"] * cohort["plasmid_size_bp"] / 1e6


# %% 3. Build the model view (A) and the intuitive data processing view (B)
ID_COLUMNS = ["sample_id", "group_id", "construct_id", "biological_replicate", "time_h", "time_window",
              "target_pcn", "qpcr_lower", "qpcr_upper"]
s6_gpr = cohort[ID_COLUMNS].copy()
s6_gpr["observed"] = cohort["target_pcn"].to_numpy(float)
s6_gpr["predicted"] = cohort["predicted"].to_numpy(float)
s6_gpr["prediction_std"] = cohort["prediction_std"].to_numpy(float)
s6_gpr["prediction_95_low"] = cohort["lower_95"].to_numpy(float)    # GPR: predicted - 1.96 SD; EpICL: 2.5 % quantile
s6_gpr["prediction_95_high"] = cohort["upper_95"].to_numpy(float)   # GPR: predicted + 1.96 SD; EpICL: 97.5 % quantile
s6_white = cohort[ID_COLUMNS + ["qpcr_pdna_mbp_per_ce", "qpcr_pdna_lower_mbp_per_ce",
                                "qpcr_pdna_upper_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell"]].copy()


# %% 4. Plot (split on time_h = 6 h), qPCR SD bars and legend
figure, statistics, _, ols_prediction = plot_flask_gpr_intuitive_split(
    s6_gpr, s6_white, CONSTRUCT_ORDER, CONSTRUCT_LABELS, CONSTRUCT_COLORS,
    panel_label_size=PUBLICATION["text"]["panel_labelsize"], width_mm=170, height_mm=90,
    split_hour=6, split_column="time_h", model_label=LABEL,
)
figure.subplots_adjust(left=.09, right=.96, bottom=.24, top=.77, wspace=.38)
figure.axes[0].set_ylabel(f"{LABEL} predicted PCN [-]")
add_qpcr_sd(figure.axes[0], s6_gpr, "observed", "predicted", "qpcr_lower", "qpcr_upper")
add_qpcr_sd(figure.axes[1], s6_white, "qpcr_pdna_mbp_per_ce", "FCM_excess_pDNA_Mbp_per_cell",
            "qpcr_pdna_lower_mbp_per_ce", "qpcr_pdna_upper_mbp_per_ce")
append_sd_legend(figure)
annotations = [text for axis in figure.axes for text in axis.texts if text.get_text().startswith("All:")]
annotation_text = [text.get_text() for text in annotations]


# %% 5. Save
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)


# %% 6. Export exact plotted data, statistics and OLS band
s6_gpr.to_csv(RESULTS.tables / "S6_panel_A_exact_data.csv", index=False)
s6_white.to_csv(RESULTS.tables / "S6_panel_B_exact_data.csv", index=False)
statistics.to_csv(RESULTS.tables / "S6_statistics_time_h_split.csv", index=False)
ols_prediction.to_csv(RESULTS.tables / "S6_OLS_prediction.csv", index=False)


# %% 7. Report
report = f"""Supplementary S6 ({LABEL}) from the released flask master and the held out predictions

Inputs: flask/flask_master.xlsx; {LOCO_PREDICTIONS.relative_to(CODE_ROOT).as_posix()}
Cohort: {len(cohort)} samples, {cohort['group_id'].nunique()} cultivations, split on time_h at 6 h.
Max abs difference master qPCR PCN versus the observed column of the ML table: {observed_difference:.3g}
Statistics (panel A: {LABEL} held out predictions; panel B: qPCR derived pDNA versus FCM excess pDNA; MAE in PCN):
{statistics.to_string(index=False)}
Annotations:
{chr(10).join(annotation_text)}
No model trained, no random numbers.
"""
print(report)
