"""Supplementary Figure S2: gating workflow of one FCS file.

The input is the single low-copy control file in fcs/Supplement_S2/6403bp_F_plasmid/.
Panels show the fixed cell gates and event counts after each step.
No model is fitted and no random numbers are used.
Outputs: results/{figures,tables}/Supplement_S2/.
"""

# %% 1. Imports, paths and publication settings
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import flowkit as fk
import matplotlib.pyplot as plt
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))
sys.dont_write_bytecode = True

from common.release_data import RELEASE_ROOT, ResultDirectories, fcs_file # noqa: E402
from f2_gating import (  # noqa: E402
    DRAQ5_CHANNEL, FSC_ASPECT_CHANNEL, FSC_CHANNEL, SSC_ASPECT_CHANNEL, SSC_CHANNEL, g_strat_fixed,
)
from final_publication import apply_publication_config, figure_size, panel_label, save_figure_triplet  # noqa: E402
from gating_workflow import gated_event_table, gating_step_summary  # noqa: E402
from gating_workflow_figures import plot_event_funnel, plot_final_signal, plot_gate_panel  # noqa: E402

CONFIG = json.loads((CODE_ROOT / "config/publication_config.json").read_text(encoding="utf-8"))
apply_publication_config(CONFIG)
STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)


# %% 2. Load the representative FCS file
files = list(fcs_file("Supplement_S2").glob("*/*.fcs"))
if len(files) != 1:
    raise RuntimeError(f"Expected one FCS file for Supplement S2, found {len(files)}")
FCS_PATH = files[0]


# %% 3. Apply the fixed cell gate
sample = fk.Sample(str(FCS_PATH), filename_as_id=True)
events = gated_event_table(sample, g_strat_fixed)
summary = gating_step_summary(events, g_strat_fixed, DRAQ5_CHANNEL)
gate_labels = {"root": "All events", "rect_Aspect_ratio": "Aspect ratio",
               "poly_gate_bacteria": "Bacteria", "poly_gate_singlets": "Singlets",
               "rect_DRAQ5_FSC": "DRAQ5 positive"}
summary.insert(1, "gate_label", summary["gate_name"].map(gate_labels))


# %% 4. Define the four gate panels
gate_paths = {name: path for name, path in g_strat_fixed.get_gate_ids()}
panels = [
    {"gate": "rect_Aspect_ratio", "parent": "root", "x": FSC_ASPECT_CHANNEL,
     "y": SSC_ASPECT_CHANNEL, "xscale": "linear", "yscale": "linear",
     "extent": (0, 1, 0, 1), "xlim": (-.02, 1.02), "ylim": (-.02, 1.02),
     "xlabel": "FSC aspect ratio", "ylabel": "SSC aspect ratio", "title": "Aspect ratio"},
    {"gate": "poly_gate_bacteria", "parent": "rect_Aspect_ratio", "x": FSC_CHANNEL,
     "y": SSC_CHANNEL, "xscale": "log", "yscale": "log",
     "xlabel": "FSC [a.u.]", "ylabel": "SSC [a.u.]", "title": "Bacteria"},
    {"gate": "poly_gate_singlets", "parent": "poly_gate_bacteria", "x": FSC_CHANNEL,
     "y": FSC_ASPECT_CHANNEL, "xscale": "log", "yscale": "linear", "ylim": (-.02, 1.05),
     "xlabel": "FSC [a.u.]", "ylabel": "FSC aspect ratio", "title": "Singlets"},
    {"gate": "rect_DRAQ5_FSC", "parent": "poly_gate_singlets", "x": FSC_CHANNEL,
     "y": DRAQ5_CHANNEL, "xscale": "log", "yscale": "log", "xlim": (300, 20000),
     "xlabel": "FSC [a.u.]", "ylabel": "DRAQ5 [a.u.]", "title": "DRAQ5 positive"},
]
for panel in panels:
    panel["gate_path"] = gate_paths[panel["gate"]]


# %% 5. Render at 170 mm by 125 mm
figure, axes = plt.subplots(2, 3, figsize=figure_size(170, 125))
figure.subplots_adjust(left=.09, right=.98, bottom=.10, top=.95, wspace=.42, hspace=.48)
axes = axes.ravel()
plotted = []
for axis, panel in zip(axes[:4], panels):
    info = plot_gate_panel(axis, events, g_strat_fixed, panel, summary)
    info.pop("hexbin")
    plotted.append(info)
plot_final_signal(axes[4], events, "rect_DRAQ5_FSC", DRAQ5_CHANNEL, "DRAQ5 [a.u.]")
plot_event_funnel(axes[5], summary, gate_labels)
axes[5].set_xlim(0, summary["n_gate"].max() * 1.72)
step_labels = ["Aspect ratio", "Bacteria", "Singlets", "DRAQ5 positive", "DRAQ5 signal", "Events retained"]
for letter, axis, step_label in zip("ABCDEF", axes, step_labels):
    for location in ("left", "center", "right"):
        axis.set_title("", loc=location)
    axis.text(.02, 1.02, step_label, transform=axis.transAxes, ha="left", va="bottom", fontsize=8)
    for text in axis.texts:
        text.set_fontsize(7)
        text.set_bbox(None)
    axis.tick_params(labelsize=7)
    panel_label(axis, letter, CONFIG["text"]["panel_labelsize"], x=-.20)


# %% 6. Export figure and tables
save_figure_triplet(figure, RESULTS.figures, "Supplement_S2")
plt.close(figure)
summary.to_csv(RESULTS.tables / "gating_step_summary.csv", index=False)
pd.DataFrame(plotted).to_csv(RESULTS.tables / "events_plotted_per_panel.csv", index=False)


# %% 7. Report
report = f"""Supplementary Figure S2 (gating workflow of one FCS file)

Script: Figure/{STEM}.py
Release folder: {RELEASE_ROOT.name}
Source FCS: {FCS_PATH.relative_to(RELEASE_ROOT).as_posix()}
Gate definitions: fixed cell gate (f2_gating.g_strat_fixed).

Figure rendered at 170 mm by 125 mm. No model was fitted.
"""
print(report)
