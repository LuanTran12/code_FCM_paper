"""Supplementary S4: all time associations of qPCR derived, FCM excess and extracted pDNA per cell (flask).

Data (released): flask/flask_master.xlsx via common.release_data.load_flask().
Cohort: 210 plasmid bearing samples with qPCR and all 22 model feature columns (21 cultivations).
Panels: A qPCR derived pDNA vs FCM excess pDNA, B extracted pDNA vs FCM excess pDNA, C qPCR derived pDNA vs
extracted pDNA. Open symbols: before 6 h, filled: from 6 h. The OLS line and its 95 % prediction interval for an
individual observation use all 210 samples (own regression of the figure); Pearson r is given for all samples,
before 6 h and from 6 h. Observations of one cultivation are not independent, so r and the interval are descriptive.
No model is trained and no random numbers are used.
"""

# %% 1. Imports, paths and publication settings
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))

from common.release_data import CONFIG, ResultDirectories, load_flask  # noqa: E402
from final_publication import apply_publication_config, save_figure_triplet  # noqa: E402
from s4_per_cell import plot_s4_per_cell  # noqa: E402
from f3_flask_cohort import (  # noqa: E402
    CONSTRUCT_COLORS, CONSTRUCT_LABELS, CONSTRUCT_ORDER, model_feature_columns, prepare_flask_figure_cohort,
)

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
MODEL_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)


# %% 2. Load the flask master and select the 210 sample cohort
flask = load_flask()
cohort = prepare_flask_figure_cohort(flask, model_feature_columns(MODEL_CONFIG))
s4 = cohort.copy()


# %% 3. Plot, statistics and OLS intervals
figure, statistics, predictions, annotations = plot_s4_per_cell(
    s4, CONSTRUCT_ORDER, CONSTRUCT_LABELS, CONSTRUCT_COLORS, PUBLICATION["text"]["panel_labelsize"])


# %% 4. Export
annotation_text = [text.get_text() for text in annotations]
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)
columns = [
    "sample_id", "group_id", "construct_id", "biological_replicate", "time_h", "time_window",
    "plasmid_size_bp", "target_pcn", "qpcr_lower", "qpcr_upper", "qpcr_pdna_mbp_per_ce",
    "FCM_excess_pDNA_Mbp_per_cell", "offline_Yield_OD600_ug_per_OD_ml",
    "offline_OD600", "offline_Cells_events_per_ml", "extracted_pDNA_ug_per_ml", "extracted_pDNA_ug_per_cell",
    "extracted_pDNA_Mbp_per_cell",
]
s4[columns].to_csv(RESULTS.tables / "S4_exact_plotted_data.csv", index=False)
statistics.to_csv(RESULTS.tables / "S4_statistics.csv", index=False)
for letter, prediction in predictions.items():
    prediction.to_csv(RESULTS.tables / f"S4_panel_{letter}_OLS_prediction_interval.csv", index=False)


# %% 5. Report
report = f"""Supplementary S4 (flask master of the data release)

{len(s4)} samples from {s4.group_id.nunique()} cultivations.
Displayed annotations:
{chr(10).join(annotation_text)}
Statistics:
{statistics[['panel', 'window', 'n', 'pearson_r', 'ols_slope_all_samples', 'ols_intercept_all_samples']].to_string(index=False)}
Note: the released extracted_pDNA_ug_per_ml and extracted_pDNA_ug_per_cell are stored with fewer significant digits
than the plotted extracted_pDNA_Mbp_per_cell.
No model was trained. No random numbers were used.
"""
print(report)
