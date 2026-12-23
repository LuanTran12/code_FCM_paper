"""Trace the real ML scripts: no fitted model may predict a sample, or a cultivation/run, it was trained on.

Each script runs in a subprocess under tests/tools/trace_runner.py (outputs go to a temporary folder). The scripts
run in pipeline order inside one session folder, because 04 and 05 read the outputs of 03 and 04.
Run with:  python -m pytest tests/test_script_trace.py --runslow          (GPR scripts, environment of requirements.txt)
           python -m pytest tests/test_script_trace.py --runslow -m epicl (EpICL scripts, ~1.5 h on a CPU)
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1]
RUNNER = CODE_ROOT / "tests" / "tools" / "trace_runner.py"
GPR_SCRIPTS = ["01_flask_gpr_loco", "02_flask_strain_transfer", "03_reactor_gpr_loo", "04_reactor_without_control",
               "05_reactor_feature_analysis", "06_extraction_target_gpr", "20_gpr_reactor_learning_curve"]
EPICL_SCRIPTS = ["09_epicl_in_domain", "13_log_target", "16_flask_uncertainty_split", "18_epicl_paper_models",
                 "19_epicl_reactor_learning_curve"]

pytestmark = [pytest.mark.slow, pytest.mark.data]


@pytest.fixture(scope="session")
def trace_root(tmp_path_factory):
    return tmp_path_factory.mktemp("trace")


def trace(script: Path, root: Path) -> dict:
    report = root / f"{script.stem}.trace.json"
    subprocess.run([sys.executable, str(RUNNER), "--results-root", str(root), "--report", str(report), str(script)],
                   check=True, cwd=CODE_ROOT, stdout=subprocess.DEVNULL, timeout=4 * 3600)
    return json.loads(report.read_text(encoding="utf-8"))


@pytest.mark.parametrize("script", GPR_SCRIPTS + [pytest.param(s, marks=pytest.mark.epicl) for s in EPICL_SCRIPTS])
def test_script_never_predicts_what_its_model_was_trained_on(trace_root, script):
    report = trace(CODE_ROOT / "ML" / f"{script}.py", trace_root)
    assert report["fits"] > 0 and report["prediction_checks"] > 0
    assert report["events"].get("predicted_a_training_sample", 0) == 0, report["examples"]
    assert report["events"].get("predicted_a_training_group", 0) == 0, report["examples"]
    assert report["events"].get("mixed_domain_fit", 0) == 0, report["examples"]
    assert report["events"].get("predict_without_traced_fit", 0) == 0
    assert report["unmatched_share"] <= 0.01, report["rows"]


def test_tracer_flags_a_deliberately_leaky_script(tmp_path):
    """Positive control: a model trained on all reactor rows and asked to predict one of its runs must be flagged."""
    script = tmp_path / "leaky.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(CODE_ROOT)!r})
        from common.release_data import CONFIG, load_reactor
        from flowpcn.cohorts import reactor_cohort
        from flowpcn.gpr import build_gpr, fit_gpr, predict_gpr
        config = json.loads((CONFIG / "gpr.json").read_text())
        data, _, features = reactor_cohort(load_reactor(), config)
        model = build_gpr({{**config["model"], "optimizer_restarts": 0}})
        fit_gpr(model, data[features], data["target_pcn"])
        predict_gpr(model, data.loc[data["group_id"].eq("R2_Bioreactor4"), features])
    """), encoding="utf-8")
    report = trace(script, tmp_path)
    assert report["events"]["predicted_a_training_sample"] == 1
    assert report["events"]["predicted_a_training_group"] == 1
