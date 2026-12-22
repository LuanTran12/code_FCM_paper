"""Figure 2 (panels A to D), rebuilt from the released data only.

Data (all read through common.release_data):
- Panel A: eight representative FCS files, fcs/Figure_2/panel_A/<construct>/ (512 logarithmic bins). The flask master supplies qPCR PCN in plasmid copies per chromosome equivalent
  and the total DNA values used to calculate pairwise excess in Mbp per cell.
- Panel B: 28 sample FCS files, fcs/Figure_2/panel_B/samples/<construct>/. Each file is converted to total DNA per
  cell with the internal DNA standards (1C, 2C, 4C, 8C) of its own calibration set,
  fcs/Figure_2/panel_B/calibration/<set>/.
- Panels C and D: the 50 control rows of the flask master (total DNA per cell of the plasmid free and the
  low copy control cultures). The operational detection threshold is the control mean plus 1.645 SD at the same
  hour (nominal one sided 95 % normal reference, not a validated limit of detection). Copies needed are the
  threshold margin divided by the plasmid size; the interval is a percentile bootstrap (1000 iterations,
  whole control cultures, 3 plasmid free + 2 low copy, seed 20260917).
No model is fitted.

Section 2 lists the released inputs. Panel A uses flask sample IDs at the two displayed
times. Panel B uses the calibration set assigned to each FCS file. Section 3 verifies file coverage.

Random seeds: bootstrap 20260917 (panel D); jitter of the points in panel B 42.
Outputs: results/{figures,tables}/Figure_2/.
"""

# %% 1. Imports, paths and publication configuration
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.text import Text

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))
sys.dont_write_bytecode = True

from common.release_data import RELEASE_ROOT, ResultDirectories, fcs_file, load_flask  # noqa: E402
from f2_decision_limits import (  # noqa: E402
    CONTROL_LOW_COPY, CONTROL_NONE, analysis_controls, time_matched_thresholds, culture_bootstrap, exact_time_minimum_pcn,
    prepare_control_table,
)
from f2_gating import gated_draq5_values  # noqa: E402
from f2_internal_standard_calibration import (  # noqa: E402
    DNA_BIN_COLUMNS, DNA_BIN_EDGES_MBP, build_internal_standard_calibration, meanfi_to_total_dna_mbp,
    signal_to_total_dna_mbp,
)
from f2_visibility import visibility_figure  # noqa: E402
from final_publication import apply_publication_config, save_figure_triplet  # noqa: E402

STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)
PUBLICATION = json.loads((CODE_ROOT / "config/publication_config.json").read_text(encoding="utf-8"))
CULTURES = json.loads((CODE_ROOT / "config/figure2_config.json").read_text(encoding="utf-8-sig"))["cultures"]
plt.style.use(CODE_ROOT / "config/publication.mplstyle")
apply_publication_config(PUBLICATION)
plt.rcParams["savefig.bbox"] = None

# Parameters
PANEL_A_HOURS = (4, 10)  # hours displayed; hours 1 and 7 only set the common logarithmic x range
ITERATIONS, SEED = 1000, 20260917
THRESHOLD_SD = 1.645  # nominal one sided 95 % normal reference threshold, not a validated rate
PANEL_B_JITTER_SEED = 42
ECOLI_CHROMOSOME_MBP = 4.56
notes: list[str] = []


# %% 2. Released inputs
# Panel A uses the flask sample ID at 4 and 10 h. The other files only set the histogram range.
# File, construct, condition, hour, sample ID
PANEL_A_FILES = [
    ("2026_06_30_A07_1_0301RE.fcs", "6403bp", "inducible", 1, ""),
    ("2026_06_30_C02_1_0304.fcs", "6403bp", "inducible", 4, "6403bp__replica3_4h"),
    ("2026_06_30_D07_1_0307.fcs", "6403bp", "inducible", 7, ""),
    ("2026_06_30_F02_1_0310.fcs", "6403bp", "inducible", 10, "6403bp__replica3_10h"),
    ("2026_06_30_A06_1_0201RE.fcs", "6403bp_F_plasmid", "fixed_control", 1, ""),
    ("2026_06_30_C01_1_0204.fcs", "6403bp_F_plasmid", "fixed_control", 4, "6403bp_F_plasmid__replica1_4h"),
    ("2026_06_30_D06_1_0207.fcs", "6403bp_F_plasmid", "fixed_control", 7, ""),
    ("2026_06_30_F01_1_0210.fcs", "6403bp_F_plasmid", "fixed_control", 10, "6403bp_F_plasmid__replica1_10h"),
]

# Panel B uses only the FCS files and their calibration standards.
# File, construct, calibration set. File order within each construct fixes the jitter.
PANEL_B_FILES = [
    ("2026_04_30_E02_1_0110.fcs", "no_plasmid", "no_plasmid_replica1"),
    ("2026_04_30_E03_1_0210.fcs", "no_plasmid", "no_plasmid_replica1"),
    ("2026_04_30_E04_1_0310.fcs", "no_plasmid", "no_plasmid_replica1"),
    ("2026_06_30_F01_1_0210.fcs", "6403bp_F_plasmid", "6403bp_F_plasmid_replica1"),
    ("2026_07_03_E06_1_0810.fcs", "6403bp_F_plasmid", "6403bp_F_plasmid_replica2"),
    ("2026_04_30_E05_1_0410.fcs", "pUC19", "pUC19_replica1"),
    ("2026_04_30_E06_1_0510.fcs", "pUC19", "pUC19_replica1"),
    ("2026_04_30_E07_1_0610.fcs", "pUC19", "pUC19_replica1"),
    ("2026_03_20_E02_1_0110.fcs", "6403bp", "6403bp_replica1"),
    ("2026_03_20_E06_1_0510.fcs", "6403bp", "6403bp_replica1"),
    ("2026_02_05_H04_1_0406_DRAQ5.fcs", "6403bp", "6403bp_replica1"),
    ("2026_06_30_F02_1_0310.fcs", "6403bp", "6403bp_replica4"),
    ("2026_07_03_E07_1_0910.fcs", "6403bp", "6403bp_replica5"),
    ("2026_03_20_E03_1_0210.fcs", "12433bp", "6403bp_replica1"),
    ("2026_03_20_E07_1_0610.fcs", "12433bp", "6403bp_replica1"),
    ("2026_02_05_H03_1_0706_DRAQ5.fcs", "12433bp", "6403bp_replica1"),
    ("2026_06_30_F03_1_0410.fcs", "12433bp", "6403bp_replica4"),
    ("2026_07_03_E08_1_1010.fcs", "12433bp", "6403bp_replica5"),
    ("2026_02_05_H07_1_0206_DRAQ5.fcs", "18460bp", "6403bp_replica1"),
    ("2026_02_05_H08_1_0306_DRAQ5.fcs", "18460bp", "6403bp_replica1"),
    ("2026_03_20_E04_1_0310.fcs", "18460bp", "6403bp_replica1"),
    ("2026_06_30_F04_1_0510.fcs", "18460bp", "6403bp_replica4"),
    ("2026_07_03_E09_1_1110.fcs", "18460bp", "6403bp_replica5"),
    ("2026_03_20_E05_1_0410.fcs", "24627bp", "6403bp_replica1"),
    ("2026_03_20_E09_1_0810.fcs", "24627bp", "6403bp_replica1"),
    ("2026_02_05_H01_1_0106_DRAQ5.fcs", "24627bp", "6403bp_replica1"),
    ("2026_06_30_F05_1_0610.fcs", "24627bp", "6403bp_replica4"),
    ("2026_07_03_E10_1_1210.fcs", "24627bp", "6403bp_replica5"),
]

# Calibration sets of panel B and the number of FCS standards in each released folder
CALIBRATION_SETS = {
    "no_plasmid_replica1": 6, "pUC19_replica1": 10, "6403bp_F_plasmid_replica1": 20,
    "6403bp_F_plasmid_replica2": 6, "6403bp_replica1": 12, "6403bp_replica4": 20, "6403bp_replica5": 6,
}

# Construct order, labels and positions of panel B (released construct names)
CONSTRUCT_ORDER = ("no_plasmid", "6403bp_F_plasmid", "pUC19", "6403bp", "12433bp", "18460bp", "24627bp")
CONSTRUCT_LABELS = ["No plasmid", "6.4 kbp low copy", "2.7 kbp (pUC19)", "6.4 kbp", "12.4 kbp", "18.46 kbp", "24.6 kbp"]
CONSTRUCT_POSITIONS = [1, 2, 3.25, 4.25, 5.25, 6.25, 7.25]
CONSTRUCT_COLORS = {"6403bp": "#2ca02c", "12433bp": "#ff7f0e", "18460bp": "#9467bd", "24627bp": "#d62728",
                 "no_plasmid": "#1f77b4", "pUC19": "#17becf", "6403bp_F_plasmid": "#8c564b"}



# %% 3. Check the lists against the released files
panel_a_dir, samples_dir, calibration_dir = (fcs_file("Figure_2", "panel_A"), fcs_file("Figure_2", "panel_B", "samples"),
                                              fcs_file("Figure_2", "panel_B", "calibration"))
released_a = {(p.parent.name, p.name) for p in panel_a_dir.glob("*/*.fcs")}
released_b = {(p.parent.name, p.name) for p in samples_dir.glob("*/*.fcs")}
listed_a = {(c, f) for f, c, *_ in PANEL_A_FILES}
listed_b = {(c, f) for f, c, *_ in PANEL_B_FILES}
if released_a != listed_a or released_b != listed_b:
    raise RuntimeError(f"File list differs from the release: A {released_a ^ listed_a}; B {released_b ^ listed_b}")
if len(PANEL_A_FILES) != 8 or len(PANEL_B_FILES) != 28:
    raise RuntimeError("Expected 8 panel A files and 28 panel B files")
released_sets = {p.name: len(list(p.glob("*.fcs"))) for p in calibration_dir.iterdir() if p.is_dir()}
if released_sets != CALIBRATION_SETS or {row[2] for row in PANEL_B_FILES} != set(CALIBRATION_SETS):
    raise RuntimeError(f"Calibration sets differ from the release: {released_sets}")
notes.append(f"File list checked: {len(listed_a)} panel A files, {len(listed_b)} panel B files, "
             f"{len(CALIBRATION_SETS)} calibration sets with {sum(CALIBRATION_SETS.values())} standards; "
             "all released files are listed and all listed files exist.")


# %% 4. Flask master: control rows (panels C and D) and rows of the displayed samples (panel A)
master = load_flask()
master_controls = master.loc[master["control_identity"].isin([CONTROL_NONE, CONTROL_LOW_COPY])]
if len(master_controls) != 50:
    raise RuntimeError(f"Expected 50 flask master control rows, found {len(master_controls)}")
control_table = prepare_control_table(master_controls)


# %% 5. Panels C and D: time matched threshold and copies needed
controls = analysis_controls(control_table)
limits = time_matched_thresholds(controls, THRESHOLD_SD)
if not ((limits.n_plasmid_free == 3) & (limits.n_low_copy == 2)).all():
    raise RuntimeError("Expected three plasmid free and two low copy cultures per hour")
bootstrap = culture_bootstrap(controls, iterations=ITERATIONS, seed=SEED)
minimum = exact_time_minimum_pcn(limits, bootstrap)

panel_c = controls.merge(limits, on="time_h", validate="many_to_one")
panel_d = minimum.loc[minimum.time_h.isin([1, 6, 10])].copy()
hourly_sd = limits.set_index("time_h")["background_sd_Mbp"]


# %% 6. Panel A: representative FCS files, gate and peak normalisation
signals = {}
for file_name, construct, condition, hour, _ in PANEL_A_FILES:
    values = gated_draq5_values(fcs_file("Figure_2", "panel_A", construct, file_name))
    if not len(values):
        raise RuntimeError(f"Empty gated distribution: {file_name}")
    signals[condition, hour] = (file_name, construct, values)
all_signals = np.concatenate([values for _, _, values in signals.values()])  # four hours set the common limits
edges = np.logspace(np.floor(np.log10(all_signals.min())), np.ceil(np.log10(all_signals.max())), 513)

master_by_id = master.set_index("sample_id")
a_rows = []
for hour in PANEL_A_HOURS:
    rows = {
        condition: master_by_id.loc[sample_id]
        for _, _, condition, time, sample_id in PANEL_A_FILES if time == hour
    }
    for condition, row in rows.items():
        if row["time_h"] != hour or row["construct_id"] != signals[condition, hour][1]:
            raise RuntimeError("Panel A sample differs from the expected time or construct")
    # Pairwise excess: calibrated total DNA of the inducible culture minus that of the single displayed low copy culture
    dna_column = "total_DNA_Mbp_per_cell_figure_pipeline"
    fcm_excess = float(rows["inducible"][dna_column] - rows["fixed_control"][dna_column])
    threshold_margin = float(THRESHOLD_SD * hourly_sd.loc[hour])
    for condition in ("inducible", "fixed_control"):
        file_name, construct, values = signals[condition, hour]
        pcn = float(rows[condition]["qpcr_pcn"])
        counts, _ = np.histogram(values, edges)
        for i, count in enumerate(counts):
            a_rows.append(dict(
                time_h=hour, condition=condition, sample_id=rows[condition].name,
                source_file=f"fcs/Figure_2/panel_A/{construct}/{file_name}",
                bin_left=edges[i], bin_right=edges[i + 1], bin_count=int(count),
                normalized_frequency=count / counts.max(), qpcr_pcn=pcn,
                mean_fluorescence_au=float(np.mean(values)),
                pairwise_excess_DNA_Mbp_per_cell=fcm_excess,
                excess_DNA_reference="displayed matched low-copy culture",
                threshold_margin_Mbp_per_cell=threshold_margin,
                above_operational_threshold=bool(fcm_excess > threshold_margin),
                gated_events=len(values)))
panel_a = pd.DataFrame(a_rows)
notes.append("Panel A reports qpcr_pcn in plasmid copies per chromosome equivalent. "
             "Pairwise excess is the difference in total DNA between the two displayed samples, "
             "in Mbp per cell.")


# %% 7. Panel B: calibrate every sample file with the internal standards of its calibration set
fits = {name: build_internal_standard_calibration(calibration_dir / name) for name in CALIBRATION_SETS}
b_rows = []
for file_name, construct, set_name in PANEL_B_FILES:
    values = gated_draq5_values(fcs_file("Figure_2", "panel_B", "samples", construct, file_name))
    if not len(values):
        raise RuntimeError(f"No gated positive DRAQ5 events: {file_name}")
    fit = fits[set_name]
    mean_mfi = float(np.mean(values))
    event_dna = signal_to_total_dna_mbp(values, fit)
    valid_event_dna = event_dna[np.isfinite(event_dna)]
    bin_counts, _ = np.histogram(valid_event_dna, bins=DNA_BIN_EDGES_MBP)
    bin_fractions = bin_counts / bin_counts.sum() if bin_counts.sum() > 0 else np.full(4, np.nan)
    b_rows.append({
        "construct_id": construct, "Filename": file_name,
        "N_events": int(values.size), "Mean_MFI": mean_mfi,
        "Mean_total_DNA_Mbp": meanfi_to_total_dna_mbp(mean_mfi, fit),
        "Calibration_folder": f"fcs/Figure_2/panel_B/calibration/{set_name}",
        "Calibration_slope": fit["slope"], "Calibration_intercept": fit["intercept"],
        "N_internal_standard_files": fit["n_standard_files"],
        **{column: float(fraction) for column, fraction in zip(DNA_BIN_COLUMNS, bin_fractions)}})
panel_b = pd.DataFrame(b_rows)
panel_b["label"] = panel_b.construct_id.map(dict(zip(CONSTRUCT_ORDER, CONSTRUCT_LABELS)))
panel_b["position"] = panel_b.construct_id.map(dict(zip(CONSTRUCT_ORDER, CONSTRUCT_POSITIONS)))
panel_b = panel_b.sort_values("position", kind="stable").reset_index(drop=True)
panel_b["plot_x"] = panel_b.position + np.random.default_rng(PANEL_B_JITTER_SEED).uniform(-.09, .09, len(panel_b))
panel_b["group_mean"] = panel_b.groupby("construct_id")["Mean_total_DNA_Mbp"].transform("mean")
panel_b["group_sd"] = panel_b.groupby("construct_id")["Mean_total_DNA_Mbp"].transform(lambda v: v.std(ddof=1))
panel_b["error_definition"] = "sample SD across cultures (ddof=1)"
notes.append("Panel B: DNA bin fractions use the calibration set of the file (as the plotted total DNA).")


# %% 8. Figure
tables = {"A": panel_a, "B": panel_b, "C": panel_c, "D": panel_d}
colors = {name: CULTURES[name]["color"] for name in ("inducible", "fixed_control")}
figure = visibility_figure(panel_a, panel_b, panel_c, panel_d, PUBLICATION, colors, CONSTRUCT_ORDER, CONSTRUCT_COLORS)
panel_a_axes = figure.axes[:2]
panel_b_ax, panel_c_ax, panel_d_ax = figure.axes[2], figure.axes[3], figure.axes[4]

panel_a_legend = panel_a_axes[0].get_legend()
panel_a_labels = ["Inducible high copy plasmid", "Low copy plasmid"]
if panel_a_legend is None or len(panel_a_legend.get_texts()) != 2:
    raise RuntimeError("Panel A legend not as expected")
for text, label in zip(panel_a_legend.get_texts(), panel_a_labels):
    text.set_text(label)

panel_b_ax.set_xticks(panel_b_ax.get_xticks(),
                      ["Plasmid-free", "6.4 kbp low copy", "2.7 kbp (pUC19)", "6.4 kbp",
                       "12.4 kbp", "18.46 kbp", "24.6 kbp"],
                      rotation=55, ha="right", rotation_mode="anchor")
panel_b_ax.tick_params(axis="x", labelsize=8, pad=2)
panel_b_ax.set_ylabel("Total DNA [Mbp cell$^{-1}$]")

panel_c_ax.set_ylabel("Total DNA [Mbp cell$^{-1}$]")
panel_c_ax.set_ylim(0, panel_c_ax.get_ylim()[1])
one_ce_line = panel_c_ax.axhline(ECOLI_CHROMOSOME_MBP, color="#777777", linewidth=0.8, linestyle=":", zorder=0)
panel_c_ax.text(0.985, ECOLI_CHROMOSOME_MBP, "1 CE = 4.56 Mbp", transform=panel_c_ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7, color="#666666")
panel_c_legend = panel_c_ax.get_legend()
if panel_c_legend is not None:
    replacements = {"Low-copy": "Low copy plasmid", "Low copy": "Low copy plasmid", "Mean": "Control mean"}
    handles = list(panel_c_legend.legend_handles)
    legend_labels = [replacements.get(t.get_text(), t.get_text()) for t in panel_c_legend.get_texts()]
    panel_c_ax.legend(handles, legend_labels, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.99),
                      ncol=1, fontsize=7, handlelength=1.6, columnspacing=0.9, labelspacing=0.35)

for artist in [a for a in panel_d_ax.collections if isinstance(a, PolyCollection)]:
    artist.remove()
panel_d_ax.set_yscale("linear")
panel_d_ax.set_ylabel("Copies needed [copies cell$^{-1}$]")
positive = panel_d["minimum_detectable_PCN"].to_numpy(float)
positive = positive[np.isfinite(positive) & (positive > 0)]
lower_limit, upper_limit = 0.0, float(np.ceil(positive.max() / 100) * 100 + 200)
panel_d_ax.set_ylim(lower_limit, upper_limit)
lower_range_limit = 500.0
inset = panel_d_ax.inset_axes([0.50, 0.48, 0.46, 0.43])
for line in panel_d_ax.lines:
    inset.plot(line.get_xdata(), line.get_ydata(), color=line.get_color(), marker=line.get_marker(),
               markersize=3.2, linewidth=0.8)
inset.set_xlim(panel_d_ax.get_xlim())
inset.set_ylim(0, lower_range_limit)
inset.set_title("Lower range", fontsize=7, pad=2)
inset.set_xticks([5, 15, 25])
inset.set_yticks([0, 100, 300, 500])
inset.tick_params(labelsize=6, pad=1)
inset.grid(axis="y", color="#E1E1E1", linewidth=0.4)
panel_d_legend = panel_d_ax.get_legend()
if panel_d_legend is not None:
    panel_d_legend.remove()
    panel_d_ax.legend(panel_d_ax.lines, [line.get_label() for line in panel_d_ax.lines], loc="lower center",
                      bbox_to_anchor=(0.50, 1.015), ncol=3, frameon=False, borderaxespad=0,
                      handlelength=1.5, handletextpad=0.45, columnspacing=1.0)
for artist in figure.findobj(Text):
    artist.set_text(artist.get_text().replace("cell⁻¹", "cell$^{-1}$"))


# %% 9. Export the exact plotted data and the figure
for letter, table in tables.items():
    table.to_csv(RESULTS.tables / f"Figure2_panel_{letter}.csv", index=False)
fit_table = pd.DataFrame([{"calibration_set": name, "slope": fit["slope"], "intercept": fit["intercept"],
                           "valid_standard_files": fit["n_standard_files"],
                           "released_files": CALIBRATION_SETS[name]} for name, fit in fits.items()])
fit_table.to_csv(RESULTS.tables / "Figure2B_calibration_fits.csv", index=False)
save_figure_triplet(figure, RESULTS.figures, "Figure_2")
plt.close(figure)


# %% 10. Report
report = f"""Figure 2 rebuilt from the released data

Script: Figure/{STEM}.py
Release folder: {RELEASE_ROOT.name}
Outputs: results/figures/{STEM}/, results/tables/{STEM}/

Notes
{chr(10).join('- ' + n for n in notes)}

Rows per plotted table: {', '.join(f'panel {k}: {len(v)}' for k, v in tables.items())}
Calibration fits (internal standards)
{fit_table.to_string(index=False)}
Displayed excess DNA (panel A): {', '.join(f'{h} h: {panel_a.loc[panel_a.time_h.eq(h), "pairwise_excess_DNA_Mbp_per_cell"].iloc[0]:.2f} Mbp cell-1' for h in PANEL_A_HOURS)}
Panel D y axis upper limit: {upper_limit:g}
Threshold: control mean + {THRESHOLD_SD} SD at the same hour (operational detection threshold, not a validated limit of detection).
Random seeds: bootstrap {SEED} ({ITERATIONS} iterations); panel B jitter {PANEL_B_JITTER_SEED}.
No model was fitted.
"""
print(report)
