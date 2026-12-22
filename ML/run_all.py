"""Run the complete ML pipeline in order (about 2 minutes). Usage: python ML/run_all.py

Each script reads only the released master tables (common.release_data) and config/gpr.json and writes
to results/{tables,models}/<script name>/. Scripts 04 and 05 read outputs of scripts 03 and 04, so the order matters.
"""
from pathlib import Path
import subprocess
import sys
import time

ML_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "01_flask_gpr_loco.py",
    "02_flask_strain_transfer.py",
    "03_reactor_gpr_loo.py",
    "04_reactor_without_control.py",
    "05_reactor_feature_analysis.py",
    "06_extraction_target_gpr.py",
]
for script in SCRIPTS:
    start = time.time()
    print(f"=== {script}", flush=True)
    subprocess.run([sys.executable, str(ML_DIR / script)], check=True, cwd=ML_DIR.parent)
    print(f"=== {script} finished in {time.time() - start:.0f} s", flush=True)
