"""EpICL versions of the paper's ML validations (ML/01 to ML/05) and the extraction-yield target (draft V4, S9).

Decision of the authors (2026-12-11): the ML figures of the paper use EpICL (Braun et al. 2026, arXiv:2612.04473;
package epicl 0.1.0, small model, weights PotoSacho/epicl v1.0.0, seed 42; config/epicl.json). EpICL is an
in-context regressor: no kernel or hyperparameter fitting, one forward pass conditions on the training rows. Cohorts,
features and held-out groups are exactly those of ML/01 to ML/05, so every EpICL prediction pairs with a GPR
prediction of the same sample:
  A  flask, each of the 21 cultivations held out, 23 features                 (as ML/01; Fig 5, S6)
  B  flask strain transfer, Forward (18460bp held out) / Reverse (DH5alpha)    (as ML/02; S7)
  C  reactor, each of the 8 runs held out, the four feature sets of ML/03     (Fig 6: "Full reactor", 26 features)
  D  reactor without the non-induced run R1 in training, R2 to R4 held out    (as ML/04; S8 E)
  E  reactor: ten feature scenarios on the 112 evaluation rows and grouped permutation importance (30 repeats; the
     same permutations as ML/05: numpy default_rng(42), same loop order)     (as ML/05; S8 A to D, F)
  F  target = extraction-derived plasmid DNA per cell [Mbp cell^-1] instead of qPCR PCN, flask (23 features, each
     cultivation held out) and reactor (26 features, each run held out, the 110 cohort rows with a yield), EpICL and
     the GPR. Target as in ML/06: OD specific yield x OD600 / FCM cell concentration, in Mbp cell^-1. The GPR
     rows reproduce ML/06 and Supplement S9 (r = 0.918, MAE 1.34, n = 70; r = 0.822, MAE 0.51, n = 40).
EpICL's predictive law is a warped Student-t: its 95 % interval (lower_95, upper_95) is not symmetric about the
prediction and is stored as such; the GPR interval is mean +- 1.96 SD. sigma_epistemic / sigma_aleatoric split the
EpICL predictive SD (sigma_e^2 + sigma_a^2 = SD^2); mean_lower/upper_95 is the interval of the mean (epistemic only).
Checks: A and C reproduce ML/09 (EpICL-small) when its table exists; the batched permutation baseline equals E.
Statistics (G): the rows of draft Table S3 a/b for both models on identical samples, plus PCN >= 100 accuracy.
Usage: python ML/18_epicl_paper_models.py   (env fcm_epicl, CPU, ~15 min). Outputs: results/tables/18_epicl_paper_models/.
"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask, load_reactor
from flowpcn import metrics
from flowpcn.gpr import fit_predict_gpr
from ML.functions.reactor_evaluation import reactor_evaluation_rows
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort, load_reactor_v04_cohort_from_release, reactor_feature_list
from ML.functions import epicl_transfer as ep

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
TABLES = CODE_ROOT / "results/tables"
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
EPICL = json.loads((CONFIG_DIR / "epicl.json").read_text(encoding="utf-8"))["epicl"]
Z, HIGH = metrics.Z95_ROUNDED, 100.0  # GPR interval as flowpcn.gpr.INTERVAL_Z; "high PCN" threshold of the accuracy checks
EPICL_COLUMNS = ["predicted", "prediction_std", "lower_95", "upper_95", "mean_lower_95", "mean_upper_95",
                 "sigma_epistemic", "sigma_aleatoric", "logpdf", "pit"]
SCATTER, DNA, BIOMASS, PROCESS = (CONFIG[k] for k in ("scatter", "dna", "biomass", "reactor_process"))
FLASK_META = ["sample_id", "group_id", "time_h", "construct_id", "time_window"]
REACTOR_META = ["sample_id", "group_id", "time_h"]
BIG = ["18460bp", "18460bp_DH5a"]
start = time.time()

flask, _, F_FLASK = load_flask_v04_1_cohort(load_flask(), CONFIG)
reactor, _, F_REACTOR = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
assert len(flask) == 210 and len(F_FLASK) == 23 and len(reactor) == 122
assert F_REACTOR == reactor_feature_list(CONFIG) and len(F_REACTOR) == 26
CULTIVATIONS, RUNS = sorted(flask["group_id"].unique()), sorted(reactor["group_id"].unique())


def epicl(train, test, features, target="target_pcn"):
    out = ep.fit_predict(train, test, features, target, EPICL, joint=False)
    return {k: out[k] for k in EPICL_COLUMNS}


def gpr(train, test, features, target):
    out = fit_predict_gpr(train, test, features, target, settings=CONFIG["model"], z=Z, observed=test[target])
    return {k: out[k] for k in ("predicted", "prediction_std", "lower_95", "upper_95", "logpdf")}


def block(test, meta, out, target="target_pcn", **labels):
    frame = test[meta].copy()
    for key, value in labels.items():
        frame[key] = value
    frame["observed"] = test[target].to_numpy(float)
    for key, value in out.items():
        frame[key] = value
    return frame.reset_index(drop=True)


def reproduces_ml09(new, scope, feature_set):
    path = TABLES / "09_epicl_in_domain/holdout_predictions.csv"
    if not path.exists():
        print(f"ML/09 table missing: no reproduction check for {scope} / {feature_set}")
        return
    ref = pd.read_csv(path).query("model == 'EpICL-small' and scope == @scope and feature_set == @feature_set")
    j = new.merge(ref[["sample_id", "predicted", "sigma_epistemic"]], on="sample_id", suffixes=("", "_ref"),
                  validate="one_to_one")
    diff = float(max((j["predicted"] - j["predicted_ref"]).abs().max(),
                     (j["sigma_epistemic"] - j["sigma_epistemic_ref"]).abs().max()))
    print(f"reproduces ML/09 {scope} / {feature_set}: max abs difference {diff:.2e} (n = {len(j)})", flush=True)
    assert len(j) == len(new) and diff < 1e-6


# %% A) Flask, each cultivation held out (as ML/01)
flask_loco = pd.concat([block(flask.loc[flask.group_id.eq(g)], FLASK_META,
                              epicl(flask.loc[flask.group_id.ne(g)], flask.loc[flask.group_id.eq(g)], F_FLASK))
                        for g in CULTIVATIONS], ignore_index=True)
assert len(flask_loco) == 210 and flask_loco["sample_id"].is_unique
reproduces_ml09(flask_loco, "flask LOCO", "all 23 features")
print(f"A done: {time.time() - start:.0f} s", flush=True)

# %% B) Flask strain transfer (as ML/02): all cultivations of the held-out construct leave training together
TRANSFER = (("Forward", "18460bp"), ("Reverse", "18460bp_DH5a"))
transfer = []
for direction, held_out in TRANSFER:
    test, train = flask.loc[flask.construct_id.eq(held_out)], flask.loc[~flask.construct_id.eq(held_out)]
    assert set(train["group_id"]).isdisjoint(test["group_id"])
    transfer.append(block(test, FLASK_META, epicl(train, test, F_FLASK), scenario=direction))
transfer = pd.concat(transfer, ignore_index=True)
print(f"B done: {time.time() - start:.0f} s", flush=True)

# %% C) Reactor, each run held out, four feature sets (as ML/03)
FEATURE_SETS = {"DNA only": DNA, "DNA + scatter": SCATTER + DNA,
                "DNA + scatter + growth rates": SCATTER + DNA + BIOMASS,
                "Full reactor": SCATTER + DNA + BIOMASS + PROCESS}
reactor_loro = pd.concat([block(reactor.loc[reactor.group_id.eq(g)], REACTOR_META,
                                epicl(reactor.loc[reactor.group_id.ne(g)], reactor.loc[reactor.group_id.eq(g)], fs),
                                feature_set=label)
                          for label, fs in FEATURE_SETS.items() for g in RUNS], ignore_index=True)
for label in FEATURE_SETS:
    reproduces_ml09(reactor_loro.query("feature_set == @label"), "reactor LORO", label)
figure_data = reactor_loro.loc[reactor_loro["group_id"].str.endswith("Bioreactor4")
                               & reactor_loro["time_h"].between(2, 14)].reset_index(drop=True)
assert figure_data.groupby("feature_set").size().eq(52).all()
print(f"C done: {time.time() - start:.0f} s", flush=True)

# %% D) Reactor without R1 in any training fold, R2 to R4 held out (as ML/04)
EVALUATION, CONTROL = ["R2_Bioreactor4", "R3_Bioreactor4", "R4_Bioreactor4"], "R1_Bioreactor4"
without_r1 = pd.concat([block(reactor.loc[reactor.group_id.eq(g)], ["sample_id", "group_id", "time_h"],
                              epicl(reactor.loc[~reactor.group_id.isin([g, CONTROL])],
                                    reactor.loc[reactor.group_id.eq(g)], F_REACTOR))
                        for g in EVALUATION], ignore_index=True)
assert len(without_r1) == 39
print(f"D done: {time.time() - start:.0f} s", flush=True)

# %% E) Reactor feature scenarios (as ML/05): complete run holdouts, 112 evaluation rows
FAMILIES = {"DRAQ5": DNA, "Scatter": SCATTER, "Growth rates": BIOMASS, "Gas/pH": PROCESS}
SCENARIOS = {
    "Full model": F_REACTOR,
    "Without DRAQ5": [x for x in F_REACTOR if x not in DNA],
    "Without scatter": [x for x in F_REACTOR if x not in SCATTER],
    "Without growth rates": [x for x in F_REACTOR if x not in BIOMASS],
    "Without gas/pH": [x for x in F_REACTOR if x not in PROCESS],
    "DRAQ5 only": DNA, "Scatter only": SCATTER, "Growth rates only": BIOMASS, "Gas/pH only": PROCESS,
    "DRAQ5 + scatter only": DNA + SCATTER,
}
S8_DISPLAYED = ["Full model", "Without DRAQ5", "Without scatter", "DRAQ5 + scatter only"]
scenario_rows = []
for scenario, features in SCENARIOS.items():
    for g in RUNS:
        train, test = reactor.loc[reactor.group_id.ne(g)], reactor_evaluation_rows(reactor.loc[reactor.group_id.eq(g)])
        scenario_rows.append(block(test, REACTOR_META, epicl(train, test, features), scenario=scenario,
                                   held_out_group=g))
    print(f"E {scenario}: {time.time() - start:.0f} s", flush=True)
scenarios = pd.concat(scenario_rows, ignore_index=True)
assert len(scenarios) == 112 * len(SCENARIOS)

# grouped permutation importance of the full model: all permuted copies of a held-out run in one forward pass
rng = np.random.default_rng(42)
baseline_parts, permuted, fold_rows = [], {(f, r): [] for f in FAMILIES for r in range(30)}, []
for g in RUNS:
    train, test = reactor.loc[reactor.group_id.ne(g)], reactor_evaluation_rows(reactor.loc[reactor.group_id.eq(g)])
    copies, keys = [test[F_REACTOR]], [("baseline", -1)]
    for family, columns in FAMILIES.items():
        original = test[columns].to_numpy(copy=True)
        for repeat in range(30):
            shuffled = test[F_REACTOR].copy()
            shuffled.loc[:, columns] = original[rng.permutation(len(test))]
            copies.append(shuffled)
            keys.append((family, repeat))
    model = ep.make_regressor(EPICL).fit(train[F_REACTOR].to_numpy(float), train["target_pcn"].to_numpy(float))
    mean = model.predict(pd.concat(copies, ignore_index=True).to_numpy(float)).reshape(len(copies), len(test))
    observed = test["target_pcn"].to_numpy(float)
    # a row's law depends on the other rows of its query block only through EpICL's jitter (about 1e-5 relative)
    reference = scenarios.query("scenario == 'Full model' and held_out_group == @g")["predicted"].to_numpy(float)
    print(f"permutation batch {g}: max abs difference to the per-run prediction "
          f"{np.abs(mean[0] - reference).max():.1e} PCN", flush=True)
    assert np.allclose(mean[0], reference, rtol=1e-4, atol=1e-3), "batched EpICL prediction differs"
    baseline_parts.append(pd.DataFrame({"group_id": g, "sample_id": test["sample_id"].to_numpy(),
                                        "time_h": test["time_h"].to_numpy(float), "observed": observed,
                                        "predicted": mean[0]}))
    base_rmse = float(np.sqrt(np.mean((mean[0] - observed) ** 2)))
    for (family, repeat), pred in zip(keys[1:], mean[1:]):
        permuted[(family, repeat)].append(pred)
        fold_rmse = float(np.sqrt(np.mean((pred - observed) ** 2)))
        fold_rows.append({"held_out_group": g, "feature_family": family, "repeat": repeat, "n_evaluated": len(test),
                          "baseline_rmse": base_rmse, "permuted_rmse": fold_rmse, "rmse_increase": fold_rmse - base_rmse})
perm_baseline = pd.concat(baseline_parts, ignore_index=True)
assert len(perm_baseline) == 112
y112 = perm_baseline["observed"].to_numpy(float)
baseline_rmse = float(np.sqrt(np.mean((perm_baseline["predicted"].to_numpy(float) - y112) ** 2)))
perm_repeats = pd.DataFrame([{"feature_family": f, "repeat": r, "baseline_rmse": baseline_rmse,
                              "permuted_rmse": (rm := float(np.sqrt(np.mean((np.concatenate(permuted[(f, r)]) - y112) ** 2)))),
                              "rmse_increase": rm - baseline_rmse} for f in FAMILIES for r in range(30)])
perm_summary = perm_repeats.groupby("feature_family", sort=False).agg(
    baseline_rmse=("baseline_rmse", "first"), mean_rmse_increase=("rmse_increase", "mean"),
    sd_rmse_increase=("rmse_increase", "std"),
    positive_importance_fraction=("rmse_increase", lambda x: float((x > 0).mean())),
    n_repeats=("repeat", "nunique")).reset_index()
perm_summary["mean_percent_rmse_increase"] = 100 * perm_summary["mean_rmse_increase"] / perm_summary["baseline_rmse"]
print(perm_summary.round(2).to_string(index=False), flush=True)
print(f"E done: {time.time() - start:.0f} s", flush=True)

# %% F) Target = extracted plasmid DNA per cell (Supplement S9), EpICL and GPR; target exactly as in ML/06
MBP_UG = 1e6 * 650 * 1.66054e-24 * 1e6  # mass of 1 Mbp double stranded DNA in ug (as ML/06)


def extraction_target(master, yield_column, cells_column):
    """OD specific yield x OD600 / FCM cell concentration in Mbp cell^-1 (definition of ML/06), by sample_id."""
    ug_per_ml = pd.to_numeric(master[yield_column], errors="coerce") * pd.to_numeric(master["offline_OD600"],
                                                                                       errors="coerce")
    target = ug_per_ml / pd.to_numeric(master[cells_column], errors="coerce") / MBP_UG
    return pd.Series(target.to_numpy(float), index=master["sample_id"])


flask_y = flask.assign(target_yield=flask["sample_id"].map(
    extraction_target(load_flask(), "offline_Yield_OD600_ug_per_OD_ml", "offline_Cells_events_per_ml")))
reactor_y = reactor.assign(target_yield=reactor["sample_id"].map(
    extraction_target(load_reactor(), "offline_Yield_OD600 [ug/OD]", "offline_Cells [events/mL]")))
reactor_y = reactor_y.loc[np.isfinite(reactor_y["target_yield"])].reset_index(drop=True)
assert np.isfinite(flask_y["target_yield"]).all() and len(reactor_y) == 110
yield_rows = []
for domain, data, features, meta in (("flask", flask_y, F_FLASK, FLASK_META),
                                     ("reactor", reactor_y, F_REACTOR, ["sample_id", "group_id", "time_h"])):
    for g in sorted(data["group_id"].unique()):
        train, test = data.loc[data.group_id.ne(g)], data.loc[data.group_id.eq(g)]
        yield_rows.append(block(test, meta, epicl(train, test, features, "target_yield"), "target_yield",
                                model="EpICL", domain=domain))
        yield_rows.append(block(test, meta, gpr(train, test, features, "target_yield"), "target_yield",
                                model="GPR", domain=domain))
yields = pd.concat(yield_rows, ignore_index=True)
yields["displayed"] = np.where(yields["domain"].eq("flask"), yields["construct_id"].isin(BIG),
                               yields["group_id"].str.endswith("Bioreactor4") & yields["time_h"].between(2, 14))
for domain, (r_v4, mae_v4, n_v4) in {"flask": (0.918, 1.34, 70), "reactor": (0.822, 0.51, 40)}.items():
    shown = yields.query("model == 'GPR' and domain == @domain and displayed")
    r, mae = np.corrcoef(shown["observed"], shown["predicted"])[0, 1], (shown["predicted"] - shown["observed"]).abs().mean()
    print(f"GPR yield target, {domain}: r = {r:.3f}, MAE = {mae:.2f}, n = {len(shown)} (draft V4: {r_v4}, {mae_v4}, {n_v4})")
    assert len(shown) == n_v4 and abs(r - r_v4) < 5e-4 and abs(mae - mae_v4) < 5e-3
ml06_path = TABLES / "06_extraction_target_gpr/complete_cultivation_holdout_predictions.csv"
if ml06_path.exists():  # the GPR rows must equal ML/06 (same target, features, held-out groups and GPR)
    ml06 = pd.read_csv(ml06_path)
    j = yields.query("model == 'GPR'").merge(ml06[["sample_id", "domain", "observed", "predicted", "prediction_std"]],
                                             on=["sample_id", "domain"], suffixes=("", "_ml06"), validate="one_to_one")
    diff = float(max((j[c] - j[f"{c}_ml06"]).abs().max() for c in ("observed", "predicted", "prediction_std")))
    print(f"GPR yield target reproduces ML/06: max abs difference {diff:.2e} (n = {len(j)} of {len(ml06)})", flush=True)
    assert len(j) == len(ml06) == len(yields) // 2 and diff < 1e-6
else:
    print("ML/06 table missing: no reproduction check for the yield target")
print(f"F done: {time.time() - start:.0f} s", flush=True)


# %% G) Statistics of both models on identical samples (rows of draft Table S3 a and b)
def statistics(part):
    y, p = part["observed"].to_numpy(float), part["predicted"].to_numpy(float)
    e, hi = p - y, y >= HIGH
    return {"n": len(y), "pearson_r": metrics.pearson_r(y, p), "r2": metrics.r2(y, p), "rmse": metrics.rmse(y, p),
            "mae": metrics.mae(y, p), "bias": metrics.bias(y, p),
            "coverage_95": metrics.interval_coverage(y, part["lower_95"], part["upper_95"]),
            "mean_interval_width": metrics.mean_interval_width(part["lower_95"], part["upper_95"]),
            "nll": float(-np.mean(part["logpdf"])), "n_high": int(hi.sum()),
            "rmse_high": metrics.rmse(y[hi], p[hi]) if hi.any() else np.nan,
            "bias_high": metrics.bias(y[hi], p[hi]) if hi.any() else np.nan}


def gaussian(frame):
    frame = frame.copy()
    frame["lower_95"], frame["upper_95"] = frame["predicted"] - Z * frame["prediction_std"], \
        frame["predicted"] + Z * frame["prediction_std"]
    frame["logpdf"] = stats.norm.logpdf(frame["observed"], frame["predicted"], frame["prediction_std"])
    return frame


g01 = gaussian(pd.read_csv(TABLES / "01_flask_gpr_loco/cultivation_holdout_predictions.csv"))
g02 = gaussian(pd.read_csv(TABLES / "02_flask_strain_transfer/S7_transfer_predictions.csv"))
g03 = gaussian(pd.read_csv(TABLES / "03_reactor_gpr_loo/cultivation_holdout_predictions.csv"))
g04 = gaussian(pd.read_csv(TABLES / "04_reactor_without_control/predictions_without_R1_training.csv"))
g05 = gaussian(pd.read_csv(TABLES / "05_reactor_feature_analysis/S8_refit_predictions_all_runs.csv"))
br4 = lambda d: d.loc[d["group_id"].str.endswith("Bioreactor4") & d["time_h"].between(2, 14)]  # noqa: E731
early, late = (lambda d: d.loc[d["time_h"].lt(6)]), (lambda d: d.loc[d["time_h"].ge(6)])  # noqa: E731
big = lambda d: d.loc[d["construct_id"].isin(BIG)]  # noqa: E731
induced = lambda d: d.loc[d["group_id"].isin(EVALUATION)]  # noqa: E731
control = lambda d: d.loc[d["group_id"].eq(CONTROL)]  # noqa: E731
full = lambda d: d.loc[d["feature_set"].eq("Full reactor")]  # noqa: E731
full_s = lambda d: d.loc[d["scenario"].eq("Full model")]  # noqa: E731
ROWS = [  # (shown in draft V4, model description, samples, GPR rows, EpICL rows)
    ("S6 A", "Flask, all constructs", "All time points", g01, flask_loco),
    ("S6 A", "Flask, all constructs", "Before 6 h", early(g01), early(flask_loco)),
    ("S6 A", "Flask, all constructs", "From 6 h", late(g01), late(flask_loco)),
    ("Table only", "Flask, 18.46 kbp", "All time points", big(g01), big(flask_loco)),
    ("Fig 5 A", "Flask, 18.46 kbp", "Before 6 h", early(big(g01)), early(big(flask_loco))),
    ("Fig 5 C", "Flask, 18.46 kbp", "From 6 h", late(big(g01)), late(big(flask_loco))),
    ("Fig 6", "Reactor", "R1 to R4, 2 to 14 h", br4(full(g03)), br4(full(reactor_loro))),
    ("Fig 6 (subset)", "Reactor", "R2 to R4, 2 to 14 h", induced(br4(full(g03))), induced(br4(full(reactor_loro)))),
    ("S8 E", "Reactor, without R1 in training", "R2 to R4, 2 to 14 h", g04, without_r1),
    ("Table only", "Reactor", "All eight runs", full_s(g05), full_s(scenarios)),
    ("S7 A", "Flask, strain transfer", "Forward", g02.query("scenario == 'Forward'"),
     transfer.query("scenario == 'Forward'")),
    ("S7 B", "Flask, strain transfer", "Reverse", g02.query("scenario == 'Reverse'"),
     transfer.query("scenario == 'Reverse'")),
    ("Fig 6 (subset)", "Reactor", "Noninduced control, R1, 2 to 14 h", control(br4(full(g03))),
     control(br4(full(reactor_loro)))),
    ("S9 A", "Flask, extracted pDNA target [Mbp per cell]", "18.46 kbp",
     yields.query("model == 'GPR' and domain == 'flask' and displayed"),
     yields.query("model == 'EpICL' and domain == 'flask' and displayed")),
    ("S9 B", "Reactor, extracted pDNA target [Mbp per cell]", "R1 to R4, 2 to 14 h",
     yields.query("model == 'GPR' and domain == 'reactor' and displayed"),
     yields.query("model == 'EpICL' and domain == 'reactor' and displayed")),
]
table_a = []
for shown, description, samples, g_rows, e_rows in ROWS:
    assert len(g_rows) == len(e_rows) and set(g_rows["sample_id"]) == set(e_rows["sample_id"])
    for model, rows in (("GPR", g_rows), ("EpICL", e_rows)):
        table_a.append({"shown_in": shown, "model_description": description, "samples": samples, "model": model,
                        **statistics(rows)})
table_a = pd.DataFrame(table_a)
table_b = pd.DataFrame([{"scenario": s, "model": m, **statistics(br4(rows.loc[rows["scenario"].eq(s)]))}
                        for s in SCENARIOS for m, rows in (("GPR", g05), ("EpICL", scenarios))])
pd.set_option("display.width", 250)
print(table_a[["shown_in", "samples", "model", "n", "pearson_r", "rmse", "mae", "bias", "coverage_95",
               "rmse_high", "nll"]].round(3).to_string(index=False))
print(table_b[["scenario", "model", "n", "pearson_r", "rmse", "mae"]].round(3).to_string(index=False))


# %% Export (S8 file names as ML/05, so the S8 figure script reads either model)
s8 = br4(scenarios)
no_control = pd.concat([induced(br4(full_s(scenarios))).assign(model="With R1 in training"),
                        without_r1.assign(model="Without R1 in training")], ignore_index=True)
s8_metrics = pd.DataFrame([{"scenario": s, **statistics(r)} for s, r in s8.groupby("scenario", sort=False)])
no_control_metrics = pd.DataFrame([{"model": m, **statistics(r)} for m, r in no_control.groupby("model", sort=False)])
exports = {
    "flask_loco_predictions.csv": flask_loco,
    "flask_strain_transfer_predictions.csv": transfer,
    "reactor_loro_predictions.csv": reactor_loro,
    "reactor_figure_data.csv": figure_data,
    "reactor_without_R1_predictions.csv": without_r1,
    "S8_refit_predictions_all_runs.csv": scenarios,
    "S8_Bioreactor4_predictions.csv": s8.loc[s8["scenario"].isin(S8_DISPLAYED)].reset_index(drop=True),
    "S8_refit_metrics_Bioreactor4_52.csv": s8_metrics,
    "S8_no_control_predictions.csv": no_control,
    "S8_no_control_statistics.csv": no_control_metrics,
    "S8_permutation_baseline_112.csv": perm_baseline,
    "S8_permutation_repeats_112.csv": perm_repeats,
    "S8_permutation_by_fold_112.csv": pd.DataFrame(fold_rows),
    "S8_permutation_summary_112.csv": perm_summary,
    "yield_target_predictions.csv": yields,
    "model_statistics_gpr_vs_epicl.csv": table_a,
    "reactor_scenarios_gpr_vs_epicl.csv": table_b,
}
for name, table in exports.items():
    table.to_csv(RESULTS.tables / name, index=False)
print(f"done in {time.time() - start:.0f} s; outputs in {RESULTS.tables}")


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("flask", "flask_master.xlsx"), release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json", CONFIG_DIR / "epicl.json"])
