"""Calibration fits, profile statistics and plots for Supplementary Figure S1."""

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
from scipy.stats import t as student_t, ttest_ind
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.multitest import multipletests

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "publication_config.json"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    PUBLICATION_CONFIG = json.load(config_file)
plt.rcParams.update(PUBLICATION_CONFIG["matplotlib"])


# =============================================================================
# USER SETTINGS
# =============================================================================

STATUS_ORDER = ["Live", "Fixed"]
CE_ORDER = [1, 2, 4, 8]

# Absolute DNA content represented by one chromosome equivalent.
GENOME_SIZE_MBP = 4.56

COLORS = {
    "Live": "#1C911C",
    "Fixed": "#DD3719",
}
MARKERS = {
    "Live": "o",
    "Fixed": "s",
}
LINESTYLES = {
    "Live": "-",
    "Fixed": "--",
}

DPI = int(PUBLICATION_CONFIG["export"]["raster_dpi"])
FIGSIZE = (
    PUBLICATION_CONFIG["figure_sizes"]["full_width"]["width_in"],
    PUBLICATION_CONFIG["figure_sizes"]["full_width"]["calibration_figure_height_in"],
)

POINT_ALPHA = 0.55


def load_calibration_master(table):
    """Expand each released profile into its four measurements.

    profile_id is the one-based data row in the calibration master, excluding the header.
    """
    records = []
    for profile_id, row in enumerate(table.to_dict("records"), start=1):
        for ce in CE_ORDER:
            signal = float(row[f"ce{ce}_draq5_peak_median_au"])
            dna = float(row[f"ce{ce}_dna_content_mbp"])
            if not np.isfinite(dna) or abs(dna - ce * GENOME_SIZE_MBP) > 1e-9:
                raise ValueError(f"Profile {profile_id}: unexpected DNA content for CE{ce}")
            if not np.isfinite(signal) or signal <= 0:
                raise ValueError(f"Profile {profile_id}: invalid signal for CE{ce}")
            records.append({
                "profile_id": profile_id,
                "status": row["staining_workflow"],
                "stain_batch": int(row["stain_batch"]),
                "date": str(pd.Timestamp(row["measurement_date"]).date()),
                "ce": ce,
                "signal": signal,
            })
    return pd.DataFrame(records)


def add_transformed_columns(df):
    """
    Add absolute DNA content and transformed calibration variables.

    One chromosome equivalent is defined as 4.56 Mbp. The calibration is
    therefore fitted as:

        log10(DRAQ5 signal) ~ log10(DNA content in Mbp)
    """
    df = df.copy()

    df["dna_mbp"] = (
        df["ce"].astype(float)
        * GENOME_SIZE_MBP
    )
    df["log10_dna_mbp"] = np.log10(
        df["dna_mbp"]
    )
    df["log10_signal"] = np.log10(
        df["signal"].astype(float)
    )

    # Retain CE transformation only for transparent audit/export.
    df["log10_ce"] = np.log10(
        df["ce"].astype(float)
    )

    return df


def linear_fit_with_ci(x, y, alpha=0.05):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 3 or len(np.unique(x)) < 2:
        return None

    design = np.column_stack([np.ones(len(x)), x])
    inverse = np.linalg.pinv(design.T @ design)
    coefficients = inverse @ design.T @ y

    intercept, slope = coefficients
    fitted = design @ coefficients
    residuals = y - fitted
    degrees_freedom = len(y) - 2

    if degrees_freedom <= 0:
        return None

    sum_squared_error = np.sum(residuals ** 2)
    residual_variance = sum_squared_error / degrees_freedom
    covariance = residual_variance * inverse
    standard_errors = np.sqrt(np.diag(covariance))
    t_critical = student_t.ppf(1 - alpha / 2, degrees_freedom)

    total_sum_squares = np.sum((y - np.mean(y)) ** 2)
    r_squared = (
        1 - sum_squared_error / total_sum_squares
        if total_sum_squares > 0
        else np.nan
    )

    return {
        "intercept": float(intercept),
        "slope": float(slope),
        "intercept_ci": (
            float(intercept - t_critical * standard_errors[0]),
            float(intercept + t_critical * standard_errors[0]),
        ),
        "slope_ci": (
            float(slope - t_critical * standard_errors[1]),
            float(slope + t_critical * standard_errors[1]),
        ),
        "residual_variance": float(residual_variance),
        "degrees_freedom": int(degrees_freedom),
        "r_squared": float(r_squared),
        "n": int(len(y)),
        "x_mean": float(np.mean(x)),
        "sxx": float(np.sum((x - np.mean(x)) ** 2)),
    }


def prediction_band(fit, x_grid, alpha=0.05):
    """
    Pointwise prediction interval for individual future observations.

    This is wider than the confidence band of the fitted mean because it
    includes both uncertainty of the fitted line and residual scatter around
    that line.
    """
    x_grid = np.asarray(x_grid, dtype=float)

    if fit["sxx"] <= 0:
        nan_values = np.full_like(x_grid, np.nan)
        return nan_values, nan_values

    t_critical = student_t.ppf(
        1 - alpha / 2,
        fit["degrees_freedom"],
    )

    prediction = fit["intercept"] + fit["slope"] * x_grid

    standard_error = np.sqrt(
        fit["residual_variance"]
        * (
            1
            + 1 / fit["n"]
            + (x_grid - fit["x_mean"]) ** 2 / fit["sxx"]
        )
    )

    return (
        prediction - t_critical * standard_error,
        prediction + t_critical * standard_error,
    )


def fit_status_calibrations(complete_df):
    """
    Fit the pooled Live and Fixed calibration curves.

    A 99% confidence level is used for the coefficient intervals shown in
    Panel B. This does not change the fitted slope, intercept or R².
    """
    fits = {}

    for status in STATUS_ORDER:
        subset = complete_df[complete_df["status"] == status]
        fit = linear_fit_with_ci(
            subset["log10_dna_mbp"],
            subset["log10_signal"],
            alpha=0.01,
        )
        if fit is not None:
            fits[status] = fit

    return fits


def fit_each_profile(complete_df):
    records = []

    for profile_id, subset in complete_df.groupby("profile_id", sort=False):
        subset = subset.sort_values("ce")

        if set(subset["ce"]) != set(CE_ORDER):
            continue

        fit = linear_fit_with_ci(
            subset["log10_dna_mbp"],
            subset["log10_signal"],
        )
        if fit is None:
            continue

        records.append({
            "profile_id": profile_id,
            "status": subset["status"].iloc[0],
            "date": subset["date"].iloc[0],
            "stain_batch": subset["stain_batch"].iloc[0],
            "slope": fit["slope"],
            "intercept": fit["intercept"],
            "r_squared": fit["r_squared"],
        })

    return pd.DataFrame(records)




def _format_p_value(value):
    if pd.isna(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _welch_two_group_test(values_a, values_b):
    """
    Welch t-test comparing two groups of independently fitted coefficients.

    Returns the mean difference A - B, its 95% confidence interval and the
    Welch p value.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) < 2 or len(b) < 2:
        return None

    mean_difference = float(np.mean(a) - np.mean(b))
    variance_a = float(np.var(a, ddof=1))
    variance_b = float(np.var(b, ddof=1))

    term_a = variance_a / len(a)
    term_b = variance_b / len(b)
    standard_error = np.sqrt(term_a + term_b)

    denominator = (
        (term_a ** 2) / (len(a) - 1)
        + (term_b ** 2) / (len(b) - 1)
    )

    degrees_freedom = (
        (term_a + term_b) ** 2 / denominator
        if denominator > 0
        else np.nan
    )

    statistic, p_value = ttest_ind(
        a,
        b,
        equal_var=False,
        nan_policy="omit",
    )

    if np.isfinite(degrees_freedom) and standard_error > 0:
        critical_value = student_t.ppf(
            0.975,
            degrees_freedom,
        )
        ci_low = mean_difference - critical_value * standard_error
        ci_high = mean_difference + critical_value * standard_error
    else:
        ci_low = np.nan
        ci_high = np.nan

    return {
        "estimate": mean_difference,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "statistic": float(statistic),
        "df_num": 1.0,
        "df_denom": float(degrees_freedom),
        "p_value": float(p_value),
        "n_a": int(len(a)),
        "n_b": int(len(b)),
    }


def _add_two_group_profile_test(
    rows,
    data,
    parameter,
    group_column,
    level_a,
    level_b,
    analysis,
    comparison,
    role,
    family,
    note,
):
    values_a = data.loc[
        data[group_column] == level_a,
        parameter,
    ].dropna().to_numpy()

    values_b = data.loc[
        data[group_column] == level_b,
        parameter,
    ].dropna().to_numpy()

    result = _welch_two_group_test(
        values_a,
        values_b,
    )

    if result is None:
        rows.append({
            "role": role,
            "analysis": analysis,
            "comparison": comparison,
            "parameter": parameter,
            "method": "Welch t-test on independently fitted coefficients",
            "estimate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "statistic": np.nan,
            "df_num": np.nan,
            "df_denom": np.nan,
            "p_value": np.nan,
            "family": family,
            "n_a": len(values_a),
            "n_b": len(values_b),
            "note": note + " | insufficient observations",
        })
        return

    rows.append({
        "role": role,
        "analysis": analysis,
        "comparison": comparison,
        "parameter": parameter,
        "method": "Welch t-test on independently fitted coefficients",
        "estimate": result["estimate"],
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
        "statistic": result["statistic"],
        "df_num": result["df_num"],
        "df_denom": result["df_denom"],
        "p_value": result["p_value"],
        "family": family,
        "n_a": result["n_a"],
        "n_b": result["n_b"],
        "note": note,
    })


def _add_global_profile_anova(
    rows,
    data,
    parameter,
    group_column,
    analysis,
    role,
    family,
    note,
):
    groups = []
    labels = []

    for level, subset in data.groupby(
        group_column,
        observed=True,
    ):
        values = subset[parameter].dropna().to_numpy(dtype=float)
        if len(values) >= 2:
            groups.append(values)
            labels.append(str(level))

    if len(groups) < 2:
        rows.append({
            "role": role,
            "analysis": analysis,
            "comparison": f"Global {group_column} effect",
            "parameter": parameter,
            "method": "Welch ANOVA on independently fitted coefficients",
            "estimate": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "statistic": np.nan,
            "df_num": np.nan,
            "df_denom": np.nan,
            "p_value": np.nan,
            "family": family,
            "n_a": np.nan,
            "n_b": np.nan,
            "note": note + " | fewer than two groups with n>=2",
        })
        return

    result = anova_oneway(
        groups,
        use_var="unequal",
        welch_correction=True,
    )

    rows.append({
        "role": role,
        "analysis": analysis,
        "comparison": f"Global {group_column} effect ({', '.join(labels)})",
        "parameter": parameter,
        "method": "Welch ANOVA on independently fitted coefficients",
        "estimate": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "statistic": float(result.statistic),
        "df_num": float(result.df_num),
        "df_denom": float(result.df_denom),
        "p_value": float(result.pvalue),
        "family": family,
        "n_a": np.nan,
        "n_b": np.nan,
        "note": note,
    })


def run_profile_coefficient_statistics(profile_fits):
    """
    Primary profile-level statistics for Panel C.

    Statistical unit
    ----------------
    One independently fitted complete 1/2/4/8 CE calibration curve contributes:
        - one slope from log10(signal) ~ log10(DNA Mbp)
        - one intercept at 1 Mbp

    Global comparisons shown in Panel C
    ------------------------------------
    1. Live versus Fixed within each shared staining batch.
    2. Fixed measurement-day effect within each staining batch.
    3. Fixed staining-batch effect restricted to a common measurement day.

    Post-hoc comparisons
    ---------------------
    - Pairwise fixed-day comparisons within each staining batch.
    - Pairwise fixed-batch comparisons on each common measurement day.
    - Holm correction is applied separately within each pairwise family.
    """
    rows = []
    notes = []

    fixed_profiles = profile_fits.loc[
        profile_fits["status"] == "Fixed"
    ].copy()

    # ------------------------------------------------------------------
    # 1. FIXED DAY EFFECT WITHIN EACH STAINING BATCH
    # ------------------------------------------------------------------
    for stain_batch in sorted(
        fixed_profiles["stain_batch"].unique()
    ):
        batch_subset = fixed_profiles.loc[
            fixed_profiles["stain_batch"] == stain_batch
        ].copy()

        dates = sorted(
            batch_subset["date"].astype(str).unique()
        )

        if len(dates) < 2:
            notes.append(
                f"Fixed stain batch {stain_batch}: only one measurement day."
            )
            continue

        for parameter in ["slope", "intercept"]:
            # Global Welch ANOVA.
            _add_global_profile_anova(
                rows=rows,
                data=batch_subset,
                parameter=parameter,
                group_column="date",
                analysis=(
                    f"Fixed measurement days within stain batch "
                    f"{stain_batch}"
                ),
                role="Primary: fixed day stability",
                family=(
                    f"fixed_days_batch_{stain_batch}_global"
                ),
                note=(
                    "Global Welch ANOVA across measurement days using "
                    "independently fitted calibration coefficients."
                ),
            )

            # Pairwise Welch post-hoc tests.
            pairwise_family = (
                f"fixed_days_batch_{stain_batch}_"
                f"{parameter}_pairwise"
            )

            for index, date_a in enumerate(dates):
                for date_b in dates[index + 1:]:
                    pair_subset = batch_subset.loc[
                        batch_subset["date"].isin(
                            [date_a, date_b]
                        )
                    ]

                    _add_two_group_profile_test(
                        rows=rows,
                        data=pair_subset,
                        parameter=parameter,
                        group_column="date",
                        level_a=date_b,
                        level_b=date_a,
                        analysis=(
                            f"Fixed measurement days within stain batch "
                            f"{stain_batch}"
                        ),
                        comparison=f"{date_b} - {date_a}",
                        role="Post-hoc: fixed day stability",
                        family=pairwise_family,
                        note=(
                            "Pairwise Welch post-hoc comparison between "
                            "measurement days."
                        ),
                    )

    # ------------------------------------------------------------------
    # 2. FIXED STAINING-BATCH EFFECT ON COMMON MEASUREMENT DATES
    # ------------------------------------------------------------------
    date_batch_counts = (
        fixed_profiles.groupby(
            "date",
            observed=True,
        )["stain_batch"]
        .nunique()
    )

    shared_dates = sorted(
        date_batch_counts[
            date_batch_counts >= 2
        ].index.astype(str)
    )

    if not shared_dates:
        notes.append(
            "No measurement date contained at least two fixed staining "
            "batches; an isolated batch comparison was impossible."
        )

    for date in shared_dates:
        date_subset = fixed_profiles.loc[
            fixed_profiles["date"].astype(str) == date
        ].copy()

        batches = sorted(
            date_subset["stain_batch"].unique()
        )

        for parameter in ["slope", "intercept"]:
            # Always calculate one global Welch ANOVA, also when there are
            # only two staining batches. This gives Panel C one consistent
            # global p value.
            _add_global_profile_anova(
                rows=rows,
                data=date_subset,
                parameter=parameter,
                group_column="stain_batch",
                analysis=f"Fixed staining batches on {date}",
                role="Primary: fixed batch reproducibility",
                family=f"fixed_batches_same_day_{date}_global",
                note=(
                    "Global Welch ANOVA restricted to one common "
                    "measurement day."
                ),
            )

            # Pairwise post-hoc comparisons between all batch combinations.
            pairwise_family = (
                f"fixed_batches_same_day_{date}_"
                f"{parameter}_pairwise"
            )

            for index, batch_a in enumerate(batches):
                for batch_b in batches[index + 1:]:
                    pair_subset = date_subset.loc[
                        date_subset["stain_batch"].isin(
                            [batch_a, batch_b]
                        )
                    ]

                    _add_two_group_profile_test(
                        rows=rows,
                        data=pair_subset,
                        parameter=parameter,
                        group_column="stain_batch",
                        level_a=batch_b,
                        level_b=batch_a,
                        analysis=f"Fixed staining batches on {date}",
                        comparison=(
                            f"Batch {batch_b} - Batch {batch_a}"
                        ),
                        role="Post-hoc: fixed batch reproducibility",
                        family=pairwise_family,
                        note=(
                            "Pairwise Welch post-hoc comparison restricted "
                            "to the same measurement day."
                        ),
                    )

    # ------------------------------------------------------------------
    # 3. LIVE VERSUS FIXED WITHIN SHARED STAINING BATCHES
    # ------------------------------------------------------------------
    live_batches = set(
        profile_fits.loc[
            profile_fits["status"] == "Live",
            "stain_batch",
        ].unique()
    )
    fixed_batches = set(
        profile_fits.loc[
            profile_fits["status"] == "Fixed",
            "stain_batch",
        ].unique()
    )

    shared_batches = sorted(
        live_batches & fixed_batches
    )

    if not shared_batches:
        notes.append(
            "No staining batch contained both Live and Fixed profiles."
        )

    for stain_batch in shared_batches:
        batch_subset = profile_fits.loc[
            profile_fits["stain_batch"] == stain_batch
        ].copy()

        live_dates = set(
            batch_subset.loc[
                batch_subset["status"] == "Live",
                "date",
            ].astype(str)
        )
        fixed_dates = set(
            batch_subset.loc[
                batch_subset["status"] == "Fixed",
                "date",
            ].astype(str)
        )

        common_dates = sorted(
            live_dates & fixed_dates
        )

        if common_dates:
            note = (
                "Live and Fixed share staining batch and measurement date: "
                + ", ".join(common_dates)
            )
        else:
            note = (
                "Live and Fixed share the staining batch but were measured "
                "on different days; pretreatment and day remain confounded."
            )
            notes.append(
                f"Live versus Fixed, stain batch {stain_batch}: "
                "no common measurement date."
            )

        for parameter in ["slope", "intercept"]:
            _add_two_group_profile_test(
                rows=rows,
                data=batch_subset,
                parameter=parameter,
                group_column="status",
                level_a="Fixed",
                level_b="Live",
                analysis=(
                    f"Live versus Fixed within stain batch "
                    f"{stain_batch}"
                ),
                comparison="Fixed - Live",
                role="Secondary: pretreatment comparison",
                family=f"live_fixed_batch_{stain_batch}",
                note=note,
            )

    results = pd.DataFrame(rows)

    if results.empty:
        return results, notes

    results["p_holm"] = np.nan

    # Holm adjustment within each defined inferential family.
    for family, indices in results.groupby(
        "family"
    ).groups.items():
        valid_indices = [
            index
            for index in indices
            if pd.notna(
                results.loc[index, "p_value"]
            )
        ]

        if not valid_indices:
            continue

        adjusted = multipletests(
            results.loc[
                valid_indices,
                "p_value",
            ].to_numpy(dtype=float),
            method="holm",
        )[1]

        results.loc[
            valid_indices,
            "p_holm",
        ] = adjusted

    return results, notes


def save_profile_statistics(
    results,
    notes,
    output_dir,
):
    csv_path = (
        output_dir
        / "S1_profile_coefficient_tests.csv"
    )
    text_path = (
        output_dir
        / "S1_profile_coefficient_summary.txt"
    )

    if results.empty:
        report = (
            "No profile-level coefficient tests could be calculated."
        )
        text_path.write_text(
            report,
            encoding="utf-8",
        )
        return

    results.to_csv(
        csv_path,
        index=False,
    )

    printable = results[
        [
            "role",
            "analysis",
            "comparison",
            "parameter",
            "method",
            "estimate",
            "ci_low",
            "ci_high",
            "statistic",
            "df_num",
            "df_denom",
            "p_value",
            "p_holm",
            "n_a",
            "n_b",
        ]
    ].copy()

    for column in [
        "estimate",
        "ci_low",
        "ci_high",
        "statistic",
        "df_num",
        "df_denom",
        "n_a",
        "n_b",
    ]:
        printable[column] = printable[column].map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{value:.4g}"
            )
        )

    printable["p_value"] = printable[
        "p_value"
    ].map(_format_p_value)
    printable["p_holm"] = printable[
        "p_holm"
    ].map(_format_p_value)

    report_lines = [
        "SUPPLEMENTARY FIGURE S1 — PROFILE-LEVEL CALIBRATION COEFFICIENTS",
        "=" * 88,
        "",
        (
            "Statistical unit: one independently fitted "
            "1/2/4/8 CE calibration curve."
        ),
        (
            "Primary questions: fixed-sample reproducibility "
            "across days and staining batches."
        ),
        (
            "Secondary question: magnitude of the Live/Fixed "
            "difference within a shared staining batch."
        ),
        "",
        printable.to_string(index=False),
    ]

    if notes:
        report_lines.extend([
            "",
            "DESIGN NOTES",
            "- " + "\n- ".join(notes),
        ])

    report = "\n".join(
        report_lines
    )

    text_path.write_text(
        report,
        encoding="utf-8",
    )


# =============================================================================
# PLOTTING UTILITIES
# =============================================================================

def add_panel_letter(ax, letter, x=-0.20, y=1.12):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=PUBLICATION_CONFIG["text"]["panel_labelsize"],
        fontweight="bold",
        va="top",
        ha="left",
    )


def deterministic_jitter(number, width, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-width, width, size=number)


def mean_and_ci(values, alpha=0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    mean_value = np.mean(values)

    if len(values) == 1:
        return mean_value, 0.0

    standard_error = np.std(values, ddof=1) / np.sqrt(len(values))
    t_critical = student_t.ppf(1 - alpha / 2, len(values) - 1)

    return mean_value, t_critical * standard_error


# =============================================================================
# PANEL A — REAL REPLICATE-LEVEL DISTRIBUTIONS
# =============================================================================

def plot_panel_a(axes, panel_df):
    """
    Plot the distribution of measured peak medians across calibration profiles.

    Each point represents a peak median from one calibration profile.
    """
    panel_df = panel_df.copy()
    panel_df["log10_signal"] = np.log10(panel_df["signal"])

    global_min = panel_df["log10_signal"].min()
    global_max = panel_df["log10_signal"].max()
    margin = max((global_max - global_min) * 0.06, 0.02)

    y_positions = {
        "Fixed": 0,
        "Live": 1,
    }

    # Plot Live first and Fixed dashed-like markers second only affects points;
    # violins remain distinguishable by color and transparency.
    for axis_index, (ax, ce) in enumerate(zip(axes, CE_ORDER)):
        ce_df = panel_df[panel_df["ce"] == ce]

        for status in STATUS_ORDER:
            values = ce_df.loc[
                ce_df["status"] == status,
                "log10_signal",
            ].dropna().to_numpy()

            if len(values) == 0:
                continue

            position = y_positions[status]
            color = COLORS[status]

            if len(values) >= 2 and np.ptp(values) > 0:
                violin = ax.violinplot(
                    dataset=[values],
                    positions=[position],
                    vert=False,
                    widths=0.66,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                    bw_method="scott",
                )

                for body in violin["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.18)
                    body.set_linewidth(1.0)

            jitter = deterministic_jitter(
                len(values),
                width=0.14,
                seed=1000 + ce * 10 + position,
            )

            ax.scatter(
                values,
                position + jitter,
                s=19,
                marker=MARKERS[status],
                facecolors="none",
                edgecolors=color,
                linewidths=0.85,
                alpha=POINT_ALPHA,
                zorder=3,
            )

            median_value = np.median(values)
            ax.plot(
                [median_value, median_value],
                [position - 0.25, position + 0.25],
                color=color,
                linewidth=2.2,
                zorder=4,
            )

    

        ax.set_xlim(global_min - margin, global_max + margin * 2.2)
        ax.xaxis.set_major_locator(FixedLocator([3.5, 4.0, 4.5]))
        ax.set_xticklabels([3.5, 4.0, 4.5], rotation=45)
        ax.set_ylim(-0.65, 1.65)
        ax.set_title(f"{ce} CE", fontsize=plt.rcParams["axes.titlesize"], fontweight="bold", pad=7)
        ax.set_xlabel("")
        ax.grid(axis="x", alpha=0.16)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)

        if axis_index == 0:
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Fixed", "Live"])
        else:
            ax.set_yticks([0, 1])
            ax.set_yticklabels([])

    axes[0].set_ylabel("")
    axes[0].set_xlabel("")

    add_panel_letter(axes[0], "A", x=-0.36, y=1.14)




# =============================================================================
# PANEL B — POOLED CALIBRATION
# =============================================================================

def plot_panel_b(ax, complete_df, fits):
    """
    Pooled log10(DNA Mbp)-log10(signal) calibration.

    Panel B shows a 95% prediction interval, i.e. the expected range for
    individual future calibration observations around the pooled fit.
    """
    offsets = {
        "Live": -0.010,
        "Fixed": 0.010,
    }

    annotation_positions = {
        "Live": 0.97,
        "Fixed": 0.80,
    }

    mbp_tick_values = (
        np.asarray(CE_ORDER, dtype=float)
        * GENOME_SIZE_MBP
    )
    mbp_tick_values_logtransform = np.log10(mbp_tick_values)
        
    
    mbp_tick_positions = np.log10(
        mbp_tick_values
    )

    status_legend_handles = []

    for status in STATUS_ORDER:
        subset = complete_df[
            complete_df["status"] == status
        ]

        if subset.empty or status not in fits:
            continue

        fit = fits[status]
        color = COLORS[status]
        marker = MARKERS[status]
        profile_count = subset["profile_id"].nunique()

        x_values = (
            subset["log10_dna_mbp"].to_numpy()
            + offsets[status]
        )

        ax.scatter(
            x_values,
            subset["log10_signal"],
            s=27,
            marker=marker,
            facecolors="none",
            edgecolors=color,
            linewidths=0.9,
            alpha=POINT_ALPHA,
            zorder=3,
        )

        x_grid = np.linspace(
            mbp_tick_positions.min(),
            mbp_tick_positions.max(),
            250,
        )

        fitted_y = (
            fit["intercept"]
            + fit["slope"] * x_grid
        )

        lower, upper = prediction_band(
            fit,
            x_grid,
            alpha=0.05,
        )

        # 95% prediction band
        ax.fill_between(
            x_grid,
            lower,
            upper,
            facecolor=color,
            edgecolor="none",
            alpha=0.16,
            zorder=1,
        )

        ax.plot(
            x_grid,
            lower,
            color=color,
            linestyle=":",
            linewidth=1.1,
            alpha=0.95,
            zorder=2,
        )
        ax.plot(
            x_grid,
            upper,
            color=color,
            linestyle=":",
            linewidth=1.1,
            alpha=0.95,
            zorder=2,
        )

        ax.plot(
            x_grid,
            fitted_y,
            color=color,
            linestyle=LINESTYLES[status],
            linewidth=2.2,
            zorder=4,
        )

        annotation = (
            f"slope={fit['slope']:.3f} "
            f"(99% CI {fit['slope_ci'][0]:.3f}–"
            f"{fit['slope_ci'][1]:.3f})\n"
            f"intercept={fit['intercept']:.3f} "
            f"(99% CI {fit['intercept_ci'][0]:.3f}–"
            f"{fit['intercept_ci'][1]:.3f})\n"
            f"$R^2$={fit['r_squared']:.3f}"
        )

        ax.text(
            0.02,
            annotation_positions[status],
            annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=PUBLICATION_CONFIG["text"]["annotation_size"],
            color=color,
        )

        status_legend_handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle=LINESTYLES[status],
                color=color,
                markerfacecolor="white",
                markeredgecolor=color,
                label=f"{status}: {profile_count} profiles",
                markersize=5.5,
                linewidth=1.6,
            )
        )

    pi_handle = Patch(
        facecolor="0.55",
        edgecolor="0.45",
        alpha=0.16,
        label="95% prediction interval",
    )

    ax.set_xticks(
        mbp_tick_positions
    )
    
    ax.set_xticklabels(
        [
            f"{mbp:.2f}\n({ce} CE)"
            for ce, mbp in zip(
                CE_ORDER,
                mbp_tick_values_logtransform,
            )
        ]
    )
    ax.set_xlabel(
        r"$\log_{10}$(Chromosome Equivalents in Mbp)"
    )
    ax.set_ylabel(
        r"$\log_{10}$(DRAQ5 peak median)"
    )

    ax.legend(
        handles=status_legend_handles + [pi_handle],
        frameon=False,
        fontsize=plt.rcParams["legend.fontsize"],
        loc="lower right",
    )

    ax.grid(alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    add_panel_letter(
        ax,
        "B",
        x=-0.16,
        y=1.14,
    )


# =============================================================================
# PANEL C — EXPLICIT PROFILE-LEVEL COMPARISON BLOCKS
# =============================================================================

def _format_plot_p_value(value):
    if value is None or pd.isna(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _get_profile_result_p(
    profile_results,
    analysis,
    parameter,
    role_prefix=None,
    comparison=None,
):
    """
    Retrieve the raw p value for one profile-level comparison.
    """
    if profile_results is None or profile_results.empty:
        return np.nan

    subset = profile_results.loc[
        (profile_results["analysis"] == analysis)
        & (profile_results["parameter"] == parameter)
    ].copy()

    if role_prefix is not None:
        subset = subset.loc[
            subset["role"]
            .astype(str)
            .str.startswith(
                role_prefix,
                na=False,
            )
        ]

    if comparison is not None:
        subset = subset.loc[
            subset["comparison"] == comparison
        ]

    if subset.empty:
        return np.nan

    row = subset.iloc[0]

    if pd.notna(row.get("p_value", np.nan)):
        return float(row["p_value"])

    if pd.notna(row.get("p_holm", np.nan)):
        return float(row["p_holm"])

    return np.nan


def _first_shared_live_fixed_batch(profile_fits):
    live_batches = set(
        profile_fits.loc[
            profile_fits["status"] == "Live",
            "stain_batch",
        ].unique()
    )
    fixed_batches = set(
        profile_fits.loc[
            profile_fits["status"] == "Fixed",
            "stain_batch",
        ].unique()
    )

    shared = sorted(
        live_batches & fixed_batches
    )
    return shared[0] if shared else None


def _first_common_fixed_date(profile_fits):
    fixed = profile_fits.loc[
        profile_fits["status"] == "Fixed"
    ].copy()

    counts = (
        fixed.groupby(
            "date",
            observed=True,
        )["stain_batch"]
        .nunique()
    )

    dates = sorted(
        counts[
            counts >= 2
        ].index.astype(str)
    )
    return dates[0] if dates else None


def build_panel_c_comparison_groups(profile_fits):
    """
    Create three explicit comparison blocks.

    Block 1 — Pretreatment
        Live B1 versus Fixed B1, using all available complete curves from the
        shared staining batch.

    Block 2 — Measurement day
        Fixed B1 curves separated by measurement day.

    Block 3 — Staining batch
        Fixed B1/B2/B3 curves measured on one common day.

    A profile can appear in more than one block because each block answers a
    different prespecified question.
    """
    records = []
    position = 0.0

    shared_batch = _first_shared_live_fixed_batch(
        profile_fits
    )

    # ------------------------------------------------------------------
    # BLOCK 1: Live versus Fixed within the shared staining batch
    # ------------------------------------------------------------------
    if shared_batch is not None:
        records.extend([
            {
                "block": "Pretreatment",
                "group_label": "Live",
                "detail_label": f"B{shared_batch}",
                "status": "Live",
                "stain_batch": shared_batch,
                "date": None,
                "x_position": position,
            },
            {
                "block": "Pretreatment",
                "group_label": "Fixed",
                "detail_label": f"B{shared_batch}",
                "status": "Fixed",
                "stain_batch": shared_batch,
                "date": None,
                "x_position": position + 1.0,
            },
        ])
        position += 3.8

    # ------------------------------------------------------------------
    # BLOCK 2: Fixed day effect within stain batch 1
    # ------------------------------------------------------------------
    fixed_batch_1 = profile_fits.loc[
        (profile_fits["status"] == "Fixed")
        & (profile_fits["stain_batch"] == 1)
    ]

    batch_1_dates = sorted(
        fixed_batch_1["date"].astype(str).unique()
    )

    # Label measurement dates in chronological order.
    day_labels = {
        date: f"Day {day_index}"
        for day_index, date in enumerate(batch_1_dates, start=1)
    }

    for date in batch_1_dates:
        records.append({
            "block": "Measurement day",
            "group_label": day_labels[date],
            "detail_label": "Fixed B1",
            "status": "Fixed",
            "stain_batch": 1,
            "date": date,
            "x_position": position,
        })
        position += 1.0

    if batch_1_dates:
        position += 2.8

    # ------------------------------------------------------------------
    # BLOCK 3: Fixed staining batches on one common measurement day
    # ------------------------------------------------------------------
    common_date = _first_common_fixed_date(
        profile_fits
    )

    common_day_label = day_labels.get(
        str(common_date),
        "common day",
    )

    if common_date is not None:
        fixed_common_day = profile_fits.loc[
            (profile_fits["status"] == "Fixed")
            & (
                profile_fits["date"].astype(str)
                == common_date
            )
        ]

        common_batches = sorted(
            fixed_common_day["stain_batch"].unique()
        )

        for stain_batch in common_batches:
            records.append({
                "block": "Staining batch",
                "group_label": f"B{stain_batch}",
                "detail_label": (
                    "Fixed, "
                    + common_day_label
                ),
                "status": "Fixed",
                "stain_batch": stain_batch,
                "date": common_date,
                "x_position": position,
            })
            position += 1.0

    return pd.DataFrame(records)


def _values_for_panel_c_group(
    profile_fits,
    group,
    parameter,
):
    mask = (
        (profile_fits["status"] == group["status"])
        & (
            profile_fits["stain_batch"]
            == group["stain_batch"]
        )
    )

    if group["date"] is not None and not pd.isna(group["date"]):
        mask &= (
            profile_fits["date"].astype(str)
            == str(group["date"])
        )

    return (
        profile_fits.loc[
            mask,
            parameter,
        ]
        .dropna()
        .to_numpy(dtype=float)
    )


def _draw_violin_group(
    ax,
    x_position,
    values,
    status,
    seed,
):
    """
    Plot violin + individual calibration curves + mean ± 95% CI.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    color = COLORS[status]
    marker = MARKERS[status]

    if len(values) >= 2 and np.ptp(values) > 0:
        violin = ax.violinplot(
            dataset=[values],
            positions=[x_position],
            widths=0.72,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )

        for body in violin["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(0.18)
            body.set_linewidth(1.0)

    jitter = deterministic_jitter(
        len(values),
        width=0.09,
        seed=seed,
    )

    ax.scatter(
        np.full(len(values), x_position) + jitter,
        values,
        s=22,
        marker=marker,
        facecolors="white",
        edgecolors=color,
        linewidths=0.85,
        alpha=0.92,
        zorder=3,
    )

    mean_value, ci_half_width = mean_and_ci(
        values
    )

    ax.errorbar(
        x_position,
        mean_value,
        yerr=ci_half_width,
        fmt=marker,
        color=color,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.8,
        markersize=6.8,
        capsize=4,
        linewidth=1.6,
        zorder=4,
    )

    return len(values)


def _add_significance_line(
    ax,
    x_left,
    x_right,
    y,
    label,
    height,
):
    """
    Draw a conventional significance bracket over the tested conditions.
    """
    ax.plot(
        [x_left, x_left, x_right, x_right],
        [y, y + height, y + height, y],
        color="0.22",
        linewidth=1.0,
        clip_on=False,
    )

    label = re.sub(r"^p\s*=\s*<\s*", "p < ", label)  # 'p=<0.001' -> 'p < 0.001'
    label = re.sub(r"^p\s*=\s*(?=\d)", "p = ", label)  # 'p=0.326' -> 'p = 0.326'
    ax.text(
        (x_left + x_right) / 2,
        y + height,
        label,
        ha="center",
        va="bottom",
        fontsize=PUBLICATION_CONFIG["text"]["annotation_size"],
        color="0.18",
    )


def _add_block_labels(ax, groups):
    """
    Add one informative label underneath each comparison block.

    The x-axis ticks remain short; experimental context is stated once per
    block rather than repeated under every violin.
    """
    transform = ax.get_xaxis_transform()

    batch_subset = groups.loc[
        groups["block"] == "Staining batch"
    ]
    batch_context = (
        batch_subset["detail_label"].iloc[0]
        if not batch_subset.empty
        else "Fixed, common day"
    )

    block_descriptions = {
        "Pretreatment": "Pretreatment \n stain batch 1",
        "Measurement day": "Measurement day \n Fixed batch 1",
        "Staining batch": f"Staining batch \n {batch_context}",
    }

    for block, subset in groups.groupby(
        "block",
        observed=True,
        sort=False,
    ):
        x_left = float(
            subset["x_position"].min()
        )
        x_right = float(
            subset["x_position"].max()
        )
        center = (
            x_left + x_right
        ) / 2

        ax.plot(
            [x_left - 0.28, x_right + 0.28],
            [-0.17, -0.17],
            transform=transform,
            color="0.35",
            linewidth=1.2,
            clip_on=False,
        )

        ax.text(
            center,
            -0.24,
            block_descriptions.get(
                block,
                block,
            ),
            transform=transform,
            ha="center",
            va="top",
            fontsize=PUBLICATION_CONFIG["text"]["annotation_size"],
            color="0.20",
            fontweight="bold",
            clip_on=False,
        )



def _comparison_p_values(
    profile_results,
    profile_fits,
    parameter,
):
    shared_batch = _first_shared_live_fixed_batch(
        profile_fits
    )
    common_date = _first_common_fixed_date(
        profile_fits
    )

    p_live_fixed = np.nan
    if shared_batch is not None:
        p_live_fixed = _get_profile_result_p(
            profile_results=profile_results,
            analysis=(
                f"Live versus Fixed within stain batch "
                f"{shared_batch}"
            ),
            parameter=parameter,
            role_prefix="Secondary:",
            comparison="Fixed - Live",
        )

    p_day = _get_profile_result_p(
        profile_results=profile_results,
        analysis=(
            "Fixed measurement days within stain batch 1"
        ),
        parameter=parameter,
        role_prefix="Primary:",
    )

    p_batch = np.nan
    if common_date is not None:
        p_batch = _get_profile_result_p(
            profile_results=profile_results,
            analysis=(
                f"Fixed staining batches on {common_date}"
            ),
            parameter=parameter,
            role_prefix="Primary:",
        )

    return {
        "shared_batch": shared_batch,
        "common_date": common_date,
        "live_fixed": p_live_fixed,
        "day": p_day,
        "batch": p_batch,
    }


def plot_parameter_axis(
    ax,
    profile_fits,
    profile_results,
    groups,
    parameter,
    ylabel,
):
    for group_index, group in groups.iterrows():
        values = _values_for_panel_c_group(
            profile_fits=profile_fits,
            group=group,
            parameter=parameter,
        )

        n_values = _draw_violin_group(
            ax=ax,
            x_position=group["x_position"],
            values=values,
            status=group["status"],
            seed=(
                1800
                + group_index
                + (
                    500
                    if parameter == "intercept"
                    else 0
                )
            ),
        )

        ax.text(
            group["x_position"],
            0.01,
            f"n={n_values}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=PUBLICATION_CONFIG["text"]["annotation_size"],
            color=COLORS[group["status"]],
        )

    tick_labels = []

    for row in groups.itertuples(index=False):
        if row.block == "Pretreatment":
            tick_labels.append(
                row.group_label
            )
        elif row.block == "Measurement day":
            tick_labels.append(
                row.group_label
            )
        elif row.block == "Staining batch":
            tick_labels.append(
                row.group_label
            )
        else:
            tick_labels.append(
                row.group_label
            )

    ax.set_xticks(
        groups["x_position"]
    )
    ax.set_xticklabels(
        tick_labels,
        rotation=45,
        ha="center",
        fontsize=PUBLICATION_CONFIG["text"]["annotation_size"],
    )
    ax.tick_params(
        axis="x",
        pad=4,
        length=0,
    )
    ax.margins(x=0.045)

    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.17)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _add_block_labels(
        ax,
        groups,
    )

    # Reserve separate vertical levels for the three comparison lines.
    y_min, y_max = ax.get_ylim()
    original_range = y_max - y_min

    ax.set_ylim(
        y_min-0.05,
        y_max + 0.46 * original_range,
    )

    y_min, y_max = ax.get_ylim()
    full_range = y_max - y_min
    bracket_height = 0.020 * full_range

    p_values = _comparison_p_values(
        profile_results=profile_results,
        profile_fits=profile_fits,
        parameter=parameter,
    )

    # --------------------------------------------------------------
    # Pretreatment line: Live B1 versus pooled Fixed B1
    # --------------------------------------------------------------
    pretreatment = groups.loc[
        groups["block"] == "Pretreatment"
    ]

    if len(pretreatment) == 2:
        _add_significance_line(
            ax=ax,
            x_left=float(
                pretreatment["x_position"].min()
            ),
            x_right=float(
                pretreatment["x_position"].max()
            ),
            y=y_max - 0.11 * full_range,
            label=(
                f"p={_format_plot_p_value(p_values['live_fixed'])}"
            ),
            height=bracket_height,
        )

    # --------------------------------------------------------------
    # Day line: all Fixed B1 measurement days
    # --------------------------------------------------------------
    day_groups = groups.loc[
        groups["block"] == "Measurement day"
    ]

    if len(day_groups) >= 2:
        _add_significance_line(
            ax=ax,
            x_left=float(
                day_groups["x_position"].min()
            ),
            x_right=float(
                day_groups["x_position"].max()
            ),
            y=y_max - 0.22 * full_range,
            label=(
                f"p={_format_plot_p_value(p_values['day'])}"
            ),
            height=bracket_height,
        )

    # --------------------------------------------------------------
    # Batch line: all fixed batches on the common measurement day
    # --------------------------------------------------------------
    batch_groups = groups.loc[
        groups["block"] == "Staining batch"
    ]

    if len(batch_groups) >= 2:
        common_date = p_values["common_date"]
        date_label = (
            pd.to_datetime(common_date).strftime("%d Mar")
            if common_date is not None
            else "common day"
        )

        _add_significance_line(
            ax=ax,
            x_left=float(
                batch_groups["x_position"].min()
            ),
            x_right=float(
                batch_groups["x_position"].max()
            ),
            y=y_max - 0.33 * full_range,
            label=(
                f"p={_format_plot_p_value(p_values['batch'])}"
            ),
            height=bracket_height + 0.01,
        )


def plot_panel_c(
    ax_slope,
    ax_intercept,
    profile_fits,
    profile_results,
):
    groups = build_panel_c_comparison_groups(
        profile_fits
    )

    plot_parameter_axis(
        ax=ax_slope,
        profile_fits=profile_fits,
        profile_results=profile_results,
        groups=groups,
        parameter="slope",
        ylabel=r"Slope",
    )

    plot_parameter_axis(
        ax=ax_intercept,
        profile_fits=profile_fits,
        profile_results=profile_results,
        groups=groups,
        parameter="intercept",
        ylabel="Intercept",
    )


    add_panel_letter(
        ax_slope,
        "C",
        x=-0.09,
        y=1.16,
    )
