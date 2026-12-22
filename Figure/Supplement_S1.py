"""Supplementary Figure S1: DRAQ5 calibration against chromosome equivalents (panels A to C).

Data: calibration/calibration_master.xlsx of the release (through common.release_data.load_calibration), 58
complete calibration profiles (42 fixed, 16 live), each with the DRAQ5 peak medians of 1, 2, 4 and 8 chromosome
equivalents (CE; 1 CE = 4.56 Mbp).

Methods
- pooled fixed and live calibration, log10(DRAQ5 peak median) against log10(DNA content in Mbp), ordinary least
  squares, 99 % confidence intervals of slope and intercept (panel B);
- every profile is also fitted separately (4 points); slope and intercept of the profiles are the units of the
  comparisons in panel C (Welch tests, Holm adjusted where the workflow defines it, see the summary text).
The statistics are exploratory and descriptive of the calibration, p values are not a statement about
practical importance.

Each row of the calibration master is one profile.
No random numbers are used for the statistics. The jitter of the points uses fixed seeds inside the workflow.
Outputs: results/{figures,tables}/Supplement_S1/.
"""

# %% 1. Imports, paths and publication configuration
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.transforms import offset_copy

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "functions"))
sys.dont_write_bytecode = True

from common.release_data import ResultDirectories, load_calibration  # noqa: E402
import s1_calibration_workflow as wf  # noqa: E402

STEM = Path(__file__).stem
RESULTS = ResultDirectories.for_analysis(STEM)
MIN_GAP_PT = 2.0  # minimum horizontal gap between the n labels of panel C


# %% 2. Load the four measurements of each calibration profile
master = load_calibration()
complete_data = wf.add_transformed_columns(wf.load_calibration_master(master))
print(master.groupby(["staining_workflow", "stain_batch", "measurement_date"]).size().to_string())


# %% 3. Pooled calibration and individual profile fits
pooled_fits = wf.fit_status_calibrations(complete_data)
profile_fits = wf.fit_each_profile(complete_data)
profile_results, profile_notes = wf.run_profile_coefficient_statistics(profile_fits)
wf.save_profile_statistics(profile_results, profile_notes, RESULTS.tables)
complete_data.to_csv(RESULTS.tables / "S1_calibration_profiles.csv", index=False)
profile_fits.to_csv(RESULTS.tables / "S1_profile_calibration_parameters.csv", index=False)


# %% 4. Figure panels A, B and C
# Keep the point order used for the published jitter, independently of profile IDs and fits.
plot_order = [*range(1, 5), *range(29, 43), *range(5, 29), *range(43, 59)]
plot_data = complete_data.set_index("profile_id").loc[plot_order].reset_index()
plot_fits = profile_fits.set_index("profile_id").loc[plot_order].reset_index()

fig = plt.figure(figsize=wf.FIGSIZE, constrained_layout=False)
outer_grid = fig.add_gridspec(2, 2, width_ratios=[1.34, 1.4], height_ratios=[1.0, 1.03],
                              left=0.07, right=0.99, bottom=0.08, top=0.94, wspace=0.16, hspace=0.32)

# Panel A: replicate level calibration distributions
panel_a_grid = outer_grid[0, 0].subgridspec(1, 4, wspace=0.20)
axes_a = [fig.add_subplot(panel_a_grid[0, index]) for index in range(4)]
wf.plot_panel_a(axes_a, plot_data)
a_left = axes_a[0].get_position().x0
a_right = axes_a[-1].get_position().x1
a_bottom = min(axis.get_position().y0 for axis in axes_a)
a_top = max(axis.get_position().y1 for axis in axes_a)
panel_a_xlabel = fig.text((a_left + a_right) / 2, a_bottom - 0.036, r"$\log_{10}$(DRAQ5 peak median)",
                          ha="center", va="center", fontsize=plt.rcParams["axes.labelsize"])

# Panel B: pooled absolute DNA content calibration
ax_b = fig.add_subplot(outer_grid[0, 1])
wf.plot_panel_b(ax_b, plot_data, pooled_fits)
panel_b_position = ax_b.get_position()
ax_b.set_position([panel_b_position.x0, a_bottom, panel_b_position.width, a_top - a_bottom])
ax_b.yaxis.labelpad = 2
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
box = ax_b.xaxis.label.get_window_extent(renderer=renderer).transformed(fig.transFigure.inverted())
panel_a_xlabel.set_y((box.y0 + box.y1) / 2)

# Panel C: profile level coefficient comparisons
panel_c_grid = outer_grid[1, :].subgridspec(1, 2, wspace=0.16)
ax_c_slope = fig.add_subplot(panel_c_grid[0, 0])
ax_c_intercept = fig.add_subplot(panel_c_grid[0, 1])
panel_c_groups = wf.build_panel_c_comparison_groups(profile_fits)
wf.plot_panel_c(ax_c_slope, ax_c_intercept, plot_fits, profile_results)
ax_c_slope.yaxis.labelpad = 2
ax_c_intercept.yaxis.labelpad = 2
panel_c_groups.to_csv(RESULTS.tables / "S1_panel_C_groups.csv", index=False)


# %% 5. Keep the n labels of panel C apart (at least 2 pt, font size unchanged)
def n_labels(ax):
    return [t for t in ax.texts if t.get_text().startswith("n=")]


def min_horizontal_gap_pt(figure, labels) -> float:
    renderer = figure.canvas.get_renderer()
    boxes = sorted((t.get_window_extent(renderer) for t in labels), key=lambda b: b.x0)
    px_per_pt = figure.dpi / 72.0
    gaps = [(b.x0 - a.x1) / px_per_pt for a, b in zip(boxes, boxes[1:])]
    return min(gaps) if gaps else float("inf")


def separate_n_labels(figure, axes):
    """Shift neighbouring n labels sideways by half of the missing distance until 2 pt clear."""
    renderer = figure.canvas.get_renderer()
    px_per_pt = figure.dpi / 72.0
    for ax in axes:
        labels = sorted(n_labels(ax), key=lambda t: t.get_window_extent(renderer).x0)
        for _ in range(30):
            if min_horizontal_gap_pt(figure, labels) >= MIN_GAP_PT:
                break
            step = {id(t): 0.0 for t in labels}
            for left, right in zip(labels, labels[1:]):
                gap = (right.get_window_extent(renderer).x0 - left.get_window_extent(renderer).x1) / px_per_pt
                if gap < MIN_GAP_PT:
                    half = (MIN_GAP_PT - gap) / 2 + 0.1
                    step[id(left)] -= half
                    step[id(right)] += half
            for t in labels:
                if step[id(t)]:
                    t.set_transform(offset_copy(t.get_transform(), fig=figure, x=step[id(t)], units="points"))


separate_n_labels(fig, [ax_c_slope, ax_c_intercept])


# %% 6. Export
n_profiles = master.groupby("staining_workflow").size().to_dict()

for suffix in ("png", "pdf", "svg"):
    fig.savefig(RESULTS.figures / f"{STEM}.{suffix}", dpi=wf.DPI if suffix == "png" else None,
                bbox_inches=fig.bbox_inches, facecolor="white")
plt.close("all")


# %% 7. Report
summary_text = (RESULTS.tables / "S1_profile_coefficient_summary.txt").read_text(encoding="utf-8")
report = f"""Supplementary Figure S1 (calibration) rebuilt from the calibration master

Script: Figure/{STEM}.py
Data: calibration/calibration_master.xlsx, {len(master)} complete profiles ({n_profiles}), CE 1, 2, 4, 8
pandas {pd.__version__}, matplotlib {matplotlib.__version__}

Pooled fits (99 % CI)
{chr(10).join(f"{k}: slope {v['slope']:.4f}, intercept {v['intercept']:.4f}, R2 {v['r_squared']:.4f}, n points {v.get('n', '')}" for k, v in pooled_fits.items())}

Coefficient summary
{summary_text}
"""
print(report)
