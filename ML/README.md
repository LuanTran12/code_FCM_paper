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

The model code is in the package `flowpcn` (`flowpcn.gpr`, `flowpcn.cohorts`). `functions/` holds the helpers of the
strain transfer and of the reactor scenarios (S7, S8).
The models use grouped cross-validation (config key `validation_status`).
