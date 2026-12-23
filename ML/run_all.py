"""Run the ML pipeline in order. Usage (from the repository root):

    python ML/run_all.py           GPR environment (requirements.txt): 01 to 06 and 20, a few minutes
    python ML/run_all.py --epicl   EpICL environment (requirements-epicl.txt): 09, 13, 16, 18, 19, about 1.5 h on a CPU

Run the GPR set first: 04 and 05 read the outputs of 03 and 04, and the EpICL scripts compare with 01 to 06.
Inputs: the released master tables (common.release_data, FCM_RELEASE_DIR) and config/gpr.json, epicl.json,
learning_curve.json. Each script writes results/{tables,models}/<script name>/, including run_info.json.
"""
from pathlib import Path
import argparse
import importlib.util
import subprocess
import os
import sys
import time

ML_DIR = Path(__file__).resolve().parent
GPR_SCRIPTS = ["01_flask_gpr_loco.py", "02_flask_strain_transfer.py", "03_reactor_gpr_loo.py",
               "04_reactor_without_control.py", "05_reactor_feature_analysis.py", "06_extraction_target_gpr.py",
               "20_gpr_reactor_learning_curve.py"]
EPICL_SCRIPTS = ["09_epicl_in_domain.py", "13_log_target.py", "16_flask_uncertainty_split.py",
                 "18_epicl_paper_models.py", "19_epicl_reactor_learning_curve.py"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--epicl", action="store_true", help="run the EpICL scripts instead of the GPR scripts")
args = parser.parse_args()
if args.epicl and importlib.util.find_spec("epicl") is None:
    sys.exit("epicl is not installed: activate the environment of requirements-epicl.txt")
for script in EPICL_SCRIPTS if args.epicl else GPR_SCRIPTS:
    start = time.time()
    print(f"=== {script}", flush=True)
    subprocess.run([sys.executable, str(ML_DIR / script)], check=True, cwd=ML_DIR.parent)
    print(f"=== {script} finished in {time.time() - start:.0f} s", flush=True)
