"""Rebuild all figures and tables of the manuscript. Usage: python Figure/run_all.py

Run ML/run_all.py first (Figures 5 and 6, Supplements S6 to S9 and Table S2 read the tables of the ML scripts).
Outputs: results/figures/<script name>/ and results/tables/<script name>/.
"""
from pathlib import Path
import os
import subprocess
import sys
import time

FIGURE_DIR = Path(__file__).resolve().parent
SCRIPTS = sorted(p.name for p in FIGURE_DIR.glob("*.py") if p.name != "run_all.py")
for script in SCRIPTS:
    start = time.time()
    print(f"=== {script}", flush=True)
    subprocess.run([sys.executable, str(FIGURE_DIR / script)], check=True, cwd=FIGURE_DIR.parent,
                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    print(f"=== {script} finished in {time.time() - start:.0f} s", flush=True)
