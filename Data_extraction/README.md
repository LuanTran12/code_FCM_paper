# Data extraction examples

The manuscript can be reproduced by following the [main README](../README.md).
The examples here are for separate input files. Run the commands from the repository
root after installing the requirements.

Use [sample_manifest_template.csv](examples/sample_manifest_template.csv) as the
format for `sample_manifest.csv`. Each sample needs a unique `sample_id`.
Relative FCS paths are resolved from the directory containing the manifest.

```powershell
python Data_extraction/examples/01_fit_calibration.py --output calibration.json runout1.fcs runout2.fcs
python Data_extraction/examples/02_extract_features.py --manifest sample_manifest.csv --calibration calibration.json --output features.csv
```

The optional GPR example expects a combined `table.csv`. Include the extracted
features and the sample metadata described in
[03_gpr_from_features.py](examples/03_gpr_from_features.py).

```powershell
python Data_extraction/examples/03_gpr_from_features.py --features table.csv --config config/gpr.json --output predictions.csv
```
