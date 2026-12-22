"""Supplementary S3: qPCR derived pDNA over cultivation time, all 210 plasmid bearing flask samples.

Data (released): flask/flask_master.xlsx via common.release_data.load_flask().
Cohort: plasmid bearing samples with qPCR and all 22 model feature columns (210 samples, 21 cultivations).
qPCR derived pDNA [Mbp chromosome equivalent^-1] = qpcr_pcn x plasmid size [kbp] / 1000. The line is the median of
all samples at each time point. The right axis expresses the value relative to one 4.56 Mbp chromosome equivalent.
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
from final_publication import apply_publication_config, figure_size, save_figure_triplet  # noqa: E402
from f3_flask_cohort import (  # noqa: E402
    CONSTRUCT_COLORS, CONSTRUCT_LABELS, CONSTRUCT_ORDER, model_feature_columns,
    prepare_flask_figure_cohort, qpcr_pdna_mbp_per_ce,
)

PUBLICATION = json.loads((CONFIG / "publication_config.json").read_text(encoding="utf-8"))
MODEL_CONFIG = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
apply_publication_config(PUBLICATION)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)
CHROMOSOME_MBP = 4.56  # one chromosome equivalent [Mbp]


# %% 2. Load the flask master and select the 210 sample cohort
flask = load_flask()
cohort = prepare_flask_figure_cohort(flask, model_feature_columns(MODEL_CONFIG))
s3 = cohort.copy()
s3["qpcr_pdna_mbp_per_ce"] = qpcr_pdna_mbp_per_ce(s3["target_pcn"], s3["plasmid_size_kbp"])
s3_median = s3.groupby("time_h", as_index=False)["qpcr_pdna_mbp_per_ce"].median()


# %% 3. Plot
figure, axis = plt.subplots(figsize=figure_size(170, 85))
figure.subplots_adjust(left=.11, right=.88, bottom=.18, top=.76)
for construct in CONSTRUCT_ORDER:
    rows = s3.loc[s3["construct_id"].eq(construct)]
    axis.scatter(rows["time_h"], rows["qpcr_pdna_mbp_per_ce"], s=16,
                 marker="s" if construct.endswith("DH5a") else "o", color=CONSTRUCT_COLORS[construct],
                 edgecolor="black", linewidth=.25, label=CONSTRUCT_LABELS[construct])
axis.plot(s3_median["time_h"], s3_median["qpcr_pdna_mbp_per_ce"], color="black", linewidth=1, label="Median")
axis.set(xlabel="Cultivation time [h]", ylabel="qPCR derived pDNA\n[Mbp chromosome equivalent$^{-1}$]",
         xlim=(.5, 10.5), ylim=(0, None), xticks=range(1, 11))
secondary = axis.secondary_yaxis(
    "right", functions=(lambda x: 100 * x / CHROMOSOME_MBP, lambda x: x * CHROMOSOME_MBP / 100))
secondary.set_ylabel("DNA relative to one CE [%]")
axis.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=4, frameon=False, fontsize=7)


# %% 4. Export
save_figure_triplet(figure, RESULTS.figures, STEM)
plt.close(figure)
columns = ["sample_id", "group_id", "construct_id", "biological_replicate", "time_h", "plasmid_size_kbp",
           "target_pcn", "qpcr_lower", "qpcr_upper", "qpcr_pdna_mbp_per_ce"]
s3[columns].to_csv(RESULTS.tables / "S3_exact_plotted_data.csv", index=False)
s3_median.to_csv(RESULTS.tables / "S3_pooled_median.csv", index=False)


# %% 5. Report
report = f"""Supplementary S3 (flask master of the data release)

{len(s3)} plasmid bearing samples from {s3.group_id.nunique()} cultivations, time points {int(s3.time_h.min())} to {int(s3.time_h.max())} h.
qPCR derived pDNA = qpcr_pcn x plasmid_size_kbp / 1000; median over all samples at each time point (line).
Right axis: 100 x value / {CHROMOSOME_MBP} Mbp.
No model was trained. No random numbers were used.
"""
print(report)
