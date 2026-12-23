# ML: Gaussian process regression models

Run `python ML/run_all.py` from the repository root (a few minutes). Inputs: the released master tables
(`flask/flask_master.xlsx`, `reactor/reactor_master.xlsx`, location set by `FCM_RELEASE_DIR`) and
`config/gpr.json` (frozen feature lists and GPR settings, seed 42).

| Script | Model | Output folder |
|---|---|---|
| `01_flask_gpr_loco.py` | Flask V04.1, 23 features, leave one cultivation out | `results/tables/01_flask_gpr_loco/` |
| `02_flask_strain_transfer.py` | Strain transfer (Supplement S7) | `results/tables/02_flask_strain_transfer/` |
| `03_reactor_gpr_loo.py` | Reactor V04, four feature sets, leave one run out | `results/tables/03_reactor_gpr_loo/` |
| `04_reactor_without_control.py` | Reactor V04 without the non-induced control run in training | `results/tables/04_reactor_without_control/` |
| `05_reactor_feature_analysis.py` | Reactor feature scenarios and grouped permutation importance (Supplement S8) | `results/tables/05_reactor_feature_analysis/` |
| `06_extraction_target_gpr.py` | Extraction target GPR: extracted plasmid DNA per cell [Mbp cell⁻¹], flask (210 samples, leave one cultivation out) and reactor (110 samples, leave one run out), same features and model (Supplement S9) | `results/tables/06_extraction_target_gpr/` |

The model code is in the package `flowpcn` (`flowpcn.gpr`, `flowpcn.cohorts`, `flowpcn.metrics`). `functions/`
(imported as `ML.functions` from the repository root) holds the cohort checks, the helpers of the strain transfer and
of the reactor scenarios (S7, S8), the learning-curve splits and the EpICL wrapper.
The models use grouped cross-validation (config key `validation_status`): one culture or run is held out at a time,
while cultures of the same construct and runs of the same campaign stay in training (see
`tests/diagnostics/stricter_splits.py` for the stricter hold-outs).

Every script writes `run_info.json` next to its tables (time, package versions, git commit, SHA-256 of the input
tables and configs). ML/01 and ML/03 also write `cohort_exclusions.csv`: every master row left out of the model and
why. The leakage and behaviour tests of these models are in `tests/` (see the main README).

## EpICL models

EpICL (Braun et al. 2026, arXiv:2612.04473) is a pretrained in-context regressor: no kernel fitting or tuning, and its
predictive SD splits into an epistemic part (lack of data) and an aleatoric part (noise). The paper's ML figures can be
drawn from EpICL or from the GPR (`--model gpr|epicl`, see `Figure/functions/model_choice.py`). The EpICL scripts run
in a separate environment (Python 3.11, CPU, `requirements-epicl.txt`) with `python ML/run_all.py --epicl`. Settings:
`config/epicl.json` (small model, seed 42); learning curves: `config/learning_curve.json`. Run `ML/run_all.py`
first; `--epicl` then runs, in this order:

| Script | Model | Output folder |
|---|---|---|
| `09_epicl_in_domain.py` | EpICL (small and large) leave one cultivation / run out, as 01 and 03; reference for 16 and 18 | `results/tables/09_epicl_in_domain/` |
| `13_log_target.py` | GPR and EpICL on PCN and on ln PCN; its GPR flask rows (latent-mean interval) are used by 16 | `results/tables/13_log_target/` |
| `16_flask_uncertainty_split.py` | Flask: epistemic vs aleatoric SD per held-out cultivation and learning curve, EpICL and GPR (~40 min) | `results/tables/16_flask_uncertainty_split/` |
| `18_epicl_paper_models.py` | EpICL versions of 01 to 06 (same cohorts, features, held-out groups and permutations) and the GPR vs EpICL statistics (~15 min) | `results/tables/18_epicl_paper_models/` |
| `19_epicl_reactor_learning_curve.py` | Reactor learning curve with the 26 reactor features, EpICL (~15 min) | `results/tables/19_epicl_reactor_learning_curve/` |
| `20_gpr_reactor_learning_curve.py` | GPR counterpart of 19 (same splits; aleatoric SD = fitted white noise). GPR environment, ~20 s, part of `ML/run_all.py` | `results/tables/20_gpr_reactor_learning_curve/` |

Checks built into the scripts: 18 reproduces 09 (flask and reactor, EpICL) and its GPR rows of the extraction target
reproduce 06; at k = all other groups the learning curves reproduce 01 / 03 (GPR) and 09 / 18 (EpICL).
EpICL's 95 % interval is the 2.5 % to 97.5 % quantile range of a warped Student-t, so it is not symmetric about the
prediction; figures draw `lower_95` / `upper_95`, never predicted +- 1.96 SD.
