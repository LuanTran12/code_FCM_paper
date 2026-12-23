# Plasmid copy number prediction from flow cytometry

This repository reproduces Figures 2 to 6, Supplementary Figures S1 to S9 and Tables S1 and S2
from the accompanying `raw_data_FCM_paper` dataset. The models use Gaussian process
regression (GPR) with grouped validation that holds out entire cultivations.

## Reproduce the manuscript

Run these commands from the repository root with Python 3.10. The examples use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the separate `raw_data_FCM_paper` folder next to the code folder. For a different
location, set `FCM_RELEASE_DIR` to the directory containing the data subfolders.

```powershell
$env:FCM_RELEASE_DIR = "path\to\raw_data_FCM_paper"
```

Run the models first, then rebuild all figures and tables.

```powershell
python ML/run_all.py
python Figure/run_all.py
```

Each script writes its outputs under `results/tables/<script>/` or
`results/figures/<script>/`. Individual scripts can also be run from the root.
For example, `python Figure/Figure_2.py` reproduces Figure 2 without fitting a model.

### EpICL models

The ML figures (Figures 5 and 6, Supplementary Figures S6 to S9) can also be drawn from EpICL, a pretrained
in-context regressor whose predictive uncertainty splits into an epistemic part (lack of data) and an aleatoric
part (noise). EpICL needs Python 3.11, so its scripts run in a second environment. Run them after
`ML/run_all.py` and before `Figure/run_all.py` (together about 1.5 h on a CPU):

```powershell
python ML/20_gpr_reactor_learning_curve.py      # GPR environment, about 20 s
py -3.11 -m venv .venv-epicl
.\.venv-epicl\Scripts\Activate.ps1
python -m pip install -r requirements-epicl.txt
python ML/09_epicl_in_domain.py
python ML/13_log_target.py
python ML/16_flask_uncertainty_split.py
python ML/18_epicl_paper_models.py
python ML/19_epicl_reactor_learning_curve.py
```

`Figure/run_all.py` then draws each ML figure twice, from the GPR and with `--model epicl` (outputs in
`results/figures/<script>_EpICL/`), and adds the GPR versus EpICL comparison figures. A single figure:
`python Figure/Figure_6.py --model epicl`. Details: [ML/README.md](ML/README.md).

## Data used by the scripts

| Path within the dataset | Use |
|---|---|
| `calibration/calibration_master.xlsx` | Each row contains one complete profile for S1. The output `profile_id` counts data rows from 1, excluding the header. |
| `flask/flask_master.xlsx` | Flask measurements, controls and model features |
| `reactor/reactor_master.xlsx` | Reactor measurements and model features, including precomputed process features |
| `qpcr/qpcr_replicate_summary.csv` | Replicate standard deviations for the qPCR bars in Figures 5, 6 and S6 |
| `fcs/Figure_2/` | Representative files for panel A and sample and calibration files for panel B |
| `fcs/Supplement_S2/` | Single FCS file for the gating example |

The spreadsheets use the `data` sheet. The model and figure scripts use `sample_id` to
identify individual observations. The model column `group_id` is the released `run_id`
and identifies the cultivation held out during validation.

Figure 2A uses the flask measurements for the samples displayed at 4 and 10 h.
Figure 2B requires a specific set of calibration standards for each file.
Both assignments are listed in [Figure_2.py](Figure/Figure_2.py).
The script checks them against the released files.

See [the model guide](ML/README.md) for the six analyses and their output folders.
V04.1 denotes the flask model and V04 the reactor model. The feature lists and model
settings are in [config/gpr.json](config/gpr.json).

## Units

The qPCR plasmid copy number (PCN) measures plasmid copies per chromosome equivalent (CE).
Target 1 is the chromosomal reference gene `dxs` and Target 2 is the plasmid target.
The qPCR PCN models predict copies per CE. Multiplying PCN by plasmid length in Mbp gives
plasmid DNA in Mbp per CE.

FCM total and excess DNA are in Mbp per cell. Figure 2D reports the number of plasmid copies
per cell needed to exceed the FCM threshold. Comparing copies per CE with copies per cell
requires the number of chromosome equivalents per cell.

## Methods and examples

The `flowpcn` package in [Data_extraction](Data_extraction/README.md) contains the
methods below. The examples for processing your own files are optional.
The manuscript scripts use the feature tables supplied in the dataset.

| Step | Function | Methods section |
|---|---|---|
| Read FCS files (FlowKit), DRAQ5 gates | `flowpcn.gating.build_draq5_gating_strategy`, `gated_draq5_values` | Flow cytometry data processing |
| BacLight (PI/SYTO9) scatter gates, noise gate `syto9_and_pi` or `pi_only`, events per mL | `flowpcn.gating.build_pisyto9_gating_strategy`, `gated_pisyto9_scatter`, `cell_concentration` | Flow cytometry data processing |
| Run-out calibration: peak detection, trimmed medians, log-log fit | `flowpcn.calibration.detect_runout_peaks`, `fit_runout_calibration` | Calibration |
| DNA per cell (mean fluorescence and every event) | `flowpcn.calibration.convert_mean_fluorescence`, `convert_events_to_dna` | Calibration |
| 13 DRAQ5 features, 7 scatter features | `flowpcn.features.extract_dna_features`, `extract_scatter_features` | Feature extraction |
| Growth rates (first value of a group = 0) | `flowpcn.features.add_backward_log_growth_rate`, `flowpcn.cohorts.backward_log_rate` | Feature extraction |
| Reactor process features (OTR and CTR slopes, acid and base rates), reactor growth rates | `flowpcn.process_features.process_features_at_time`, `reactor_growth_rates` | Feature extraction |
| Excess DNA, decision threshold, copies per cell needed | `flowpcn.intuitive.background_by_time`, `decision_threshold`, `excess_dna`, `copies_needed` | Intuitive data processing |
| Flask (V04.1) and reactor (V04) cohorts, feature lists | `flowpcn.cohorts.flask_cohort`, `reactor_cohort` | Machine learning |
| GPR, grouped validation, 95 % intervals, metrics (r, R2, RMSE, MAE, bias, coverage) | `flowpcn.gpr.build_gpr`, `grouped_gpr_predictions`, `add_intervals`, `prediction_statistics` | Machine learning |

## Tests

Run the tests from the repository root. They use synthetic inputs.

```powershell
python -m pip install pytest
python -m pytest -q
```
