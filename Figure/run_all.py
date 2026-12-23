"""Rebuild all figures and tables of the manuscript. Usage: python Figure/run_all.py

Run ML/run_all.py first (Figures 5 and 6, Supplements S6 to S9 and Table S2 read the tables of the ML scripts), and
for the EpICL figures ML/09, 13, 16, 18 and 19 (env fcm_epicl) and ML/20 (see ML/README.md).
The ML figure scripts in MODEL_SWITCH are drawn twice: from the GPR (default) and with --model epicl.
Outputs: results/figures/<script name>[_EpICL]/ and results/tables/<script name>[_EpICL]/.
"""
from pathlib import Path
import os
import subprocess
import sys
import time

FIGURE_DIR = Path(__file__).resolve().parent
SCRIPTS = sorted(p.name for p in FIGURE_DIR.glob("*.py") if p.name != "run_all.py")
MODEL_SWITCH = {"Figure_5.py", "Figure_6.py", "Supplement_S6.py", "Supplement_S7.py", "Supplement_S8.py",
                "Supplement_S9.py"}
for script in SCRIPTS:
    for arguments in ([], ["--model", "epicl"]) if script in MODEL_SWITCH else ([],):
        start = time.time()
        print(f"=== {script} {' '.join(arguments)}", flush=True)
        subprocess.run([sys.executable, str(FIGURE_DIR / script), *arguments], check=True, cwd=FIGURE_DIR.parent,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print(f"=== {script} {' '.join(arguments)} finished in {time.time() - start:.0f} s", flush=True)
