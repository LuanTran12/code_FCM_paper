"""EpICL vs GPR in domain: the EpICL reference predictions that ML/16 and ML/18 build on.

Flask: V04.1 cohort, 23 features, leave one cultivation out (as ML/01). Reactor: V04 cohort, the four feature sets of
ML/03, leave one run out. EpICL small and large (config/epicl.json). References: GPR from ML/01 and ML/03 (run
those first); TabPFN rows are added only if a results/tables/08_tabpfn_in_domain table exists (not part of this
repository). Besides RMSE: 95 % interval coverage and width, marginal NLL (proper score of
the predictive law), EpICL's joint NLL per held-out run and its epistemic share of the predictive variance.
Usage: python ML/09_epicl_in_domain.py   (env fcm_epicl). Outputs: results/tables/09_epicl_in_domain/.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from common.release_data import CONFIG as CONFIG_DIR, ResultDirectories, load_flask, load_reactor
from flowpcn.gpr import prediction_statistics
from ML.functions.mlgpr_v04_1 import load_flask_v04_1_cohort, load_reactor_v04_cohort_from_release
from ML.functions import epicl_transfer as ep

RESULTS = ResultDirectories.for_analysis(Path(__file__).stem)
CONFIG = json.loads((CONFIG_DIR / "gpr.json").read_text(encoding="utf-8"))
EPICL = json.loads((CONFIG_DIR / "epicl.json").read_text(encoding="utf-8"))
SCATTER, DNA, BIOMASS, PROCESS = (CONFIG[k] for k in ("scatter", "dna", "biomass", "reactor_process"))
REACTOR_SETS = {"DNA only": DNA, "DNA + scatter": SCATTER + DNA, "DNA + scatter + growth rates": SCATTER + DNA + BIOMASS,
                "Full reactor": SCATTER + DNA + BIOMASS + PROCESS}

flask, _, FLASK_FEATURES = load_flask_v04_1_cohort(load_flask(), CONFIG)
reactor, _, _ = load_reactor_v04_cohort_from_release(load_reactor(), CONFIG)
tasks = [("flask LOCO", "all 23 features", flask, FLASK_FEATURES)] + \
        [("reactor LORO", label, reactor, fs) for label, fs in REACTOR_SETS.items()]

# %% EpICL predictions, every held-out group, both sizes
rows, joint = [], []
for size in EPICL["in_domain_sizes"]:
    settings = {**EPICL["epicl"], "size": size}
    for scope, label, data, features in tasks:
        for held_out in sorted(data["group_id"].unique()):
            train, test = data.loc[data["group_id"].ne(held_out)], data.loc[data["group_id"].eq(held_out)]
            out = ep.fit_predict(train, test, features, "target_pcn", settings)
            rows.append(test[["sample_id", "group_id", "time_h"]].assign(
                model=f"EpICL-{size}", scope=scope, feature_set=label, observed=test["target_pcn"].to_numpy(float),
                **{k: v for k, v in out.items() if isinstance(v, np.ndarray)}))
            joint.append({"model": f"EpICL-{size}", "scope": scope, "feature_set": label, "group_id": held_out,
                          "n": len(test), "joint_logpdf": out["joint_logpdf"], "marginal_logpdf_sum": out["logpdf"].sum(),
                          "seconds": out["seconds"]})
        print(f"EpICL-{size}: {scope} / {label} done", flush=True)
pred = pd.concat(rows, ignore_index=True)
joint = pd.DataFrame(joint)

# %% Metrics: EpICL, GPR (ML/01, ML/03) and TabPFN (ML/08) on identical held-out rows
def score(model, scope, label, part):
    return {"model": model, "scope": scope, "feature_set": label, **prediction_statistics(part), **ep.statistics(part)}


metrics = [score(m, s, f, p) for (m, s, f), p in pred.groupby(["model", "scope", "feature_set"], sort=False)]
p01 = CODE_ROOT / "results/tables/01_flask_gpr_loco/cultivation_holdout_predictions.csv"
p03 = CODE_ROOT / "results/tables/03_reactor_gpr_loo/cultivation_holdout_predictions.csv"
p08 = CODE_ROOT / "results/tables/08_tabpfn_in_domain/holdout_predictions.csv"
gauss = lambda d: d.assign(lower_95=d["predicted"] - ep.Z95 * d["prediction_std"],  # noqa: E731
                           upper_95=d["predicted"] + ep.Z95 * d["prediction_std"])
if p01.exists():
    metrics.append(score("GPR", "flask LOCO", "all 23 features", gauss(pd.read_csv(p01))))
if p03.exists():
    metrics += [score("GPR", "reactor LORO", f, gauss(p)) for f, p in pd.read_csv(p03).groupby("feature_set", sort=False)]
if p08.exists():
    for (s, f), p in pd.read_csv(p08).groupby(["scope", "feature_set"], sort=False):
        m = score("TabPFN-2.5", s, f, p)
        m["nll"] = np.nan  # TabPFN log-density not stored by ML/08
        metrics.append(m)
metrics = pd.DataFrame(metrics)
j = joint.groupby(["model", "scope", "feature_set"]).agg(joint_nll=("joint_logpdf", lambda x: -x.sum()),
                                                         marginal_nll_sum=("marginal_logpdf_sum", lambda x: -x.sum()),
                                                         n_total=("n", "sum")).reset_index()
j["joint_nll_per_obs"], j["joint_gain_per_obs"] = j["joint_nll"] / j["n_total"], \
    (j["marginal_nll_sum"] - j["joint_nll"]) / j["n_total"]
metrics = metrics.merge(j[["model", "scope", "feature_set", "joint_nll_per_obs", "joint_gain_per_obs"]],
                        on=["model", "scope", "feature_set"], how="left").sort_values(["scope", "feature_set", "model"])
pd.set_option("display.width", 250)
print(metrics[["scope", "feature_set", "model", "n", "r2", "rmse", "coverage_95", "mean_interval_width", "nll",
               "joint_nll_per_obs", "epistemic_share"]].round(3).to_string(index=False))
pred.to_csv(RESULTS.tables / "holdout_predictions.csv", index=False)
joint.to_csv(RESULTS.tables / "joint_logpdf_per_group.csv", index=False)
metrics.to_csv(RESULTS.tables / "metrics_epicl_vs_gpr_tabpfn.csv", index=False)


# %% Run record (versions, git commit, SHA-256 of inputs and configs)
from common.provenance import write_run_info  # noqa: E402
from common.release_data import release_file  # noqa: E402

write_run_info(RESULTS.tables, Path(__file__).name, inputs=[release_file("flask", "flask_master.xlsx"), release_file("reactor", "reactor_master.xlsx")], configs=[CONFIG_DIR / "gpr.json", CONFIG_DIR / "epicl.json"])
