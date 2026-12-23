"""Run one ML script with every model fit and prediction traced, then report leaks as JSON.

Usage (from the repository root):
    python tests/tools/trace_runner.py --results-root DIR --report REPORT.json ML/01_flask_gpr_loco.py

Hooks (installed before the script runs, so the script's own imports pick them up):
  sklearn Pipeline.fit / Pipeline.predict and flowpcn.gpr.predict_gpr   -> every GPR
  epicl.EpICLRegressor.fit and all its predict* / joint_logpdf methods   -> every EpICL model
Each row passed to a fit or a prediction is identified as a cohort sample (flask or reactor) by its feature values:
it is matched to the cohort row that agrees on the most columns (at least half; permutation importance shuffles
some columns). Rows of an unknown column subset or order (bare arrays) are identified by a vote over their values;
shuffled rows that no single sample explains are attributed to the group most of their values come from. The report counts, per script, predictions of a sample or of a group (cultivation / run) that the
same fitted model was trained on, fits that mix flask and reactor rows, and rows that could not be identified.
Outputs of the script go to DIR/results/... (ResultDirectories is redirected), never to the repository results/.
"""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE_ROOT), str(CODE_ROOT / "ML")]


class Identifier:
    """Map feature rows (DataFrame with names, or a bare array) to (domain, sample_id, group_id)."""

    def __init__(self, cohorts: dict, feature_lists: list[list[str]]):
        self.cohorts = cohorts
        self.by_width = {}
        for features in feature_lists:
            self.by_width.setdefault(len(features), []).append(list(features))
        # value -> cohort rows holding it, for rows of an unknown column subset or order (fallback vote)
        self.value_index = {}
        columns = sorted({c for f in feature_lists for c in f})
        for domain, table in cohorts.items():
            present = [c for c in columns if c in table.columns]
            values = table[present].to_numpy(float)
            for row in range(len(table)):
                identity = (domain, table["sample_id"].iat[row], table["group_id"].iat[row])
                for value in set(values[row].tolist()):
                    self.value_index.setdefault(value, set()).add(identity)
        self.value_index = {v: ids for v, ids in self.value_index.items() if len(ids) <= 5}  # informative values

    def _vote(self, row: np.ndarray):
        """Sample (or, for shuffled rows, group) that most of the row's informative values come from."""
        samples, groups, informative = Counter(), Counter(), 0
        for value in row.tolist():
            ids = self.value_index.get(value)
            if ids:
                informative += 1
                samples.update(ids)
                groups.update({(d, None, g) for d, _, g in ids})
        if not informative:
            return None
        identity, count = samples.most_common(1)[0]
        if count >= 0.5 * informative:
            return identity
        group, count = groups.most_common(1)[0]
        return group if count >= 0.5 * informative else None

    def _match(self, values: np.ndarray, columns: list[str]):
        best_score = np.full(len(values), -1)
        best_id = [None] * len(values)
        for domain, table in self.cohorts.items():
            if not set(columns) <= set(table.columns):
                continue
            reference = table[columns].to_numpy(float)
            equal = (values[:, None, :] == reference[None, :, :]).sum(axis=2)
            row, score = equal.argmax(axis=1), equal.max(axis=1)
            for i in np.flatnonzero(score > best_score):
                best_score[i] = score[i]
                best_id[i] = (domain, table["sample_id"].iat[row[i]], table["group_id"].iat[row[i]])
        threshold = int(np.ceil(0.5 * len(columns)))
        return [identity if s >= threshold else None for identity, s in zip(best_id, best_score)]

    def __call__(self, X):
        values = np.asarray(X, float)
        if hasattr(X, "columns"):
            best = self._match(values, [str(c) for c in X.columns])
        else:
            best = [None] * len(values)
            for columns in self.by_width.get(values.shape[1], []):
                found = self._match(values, columns)
                best = [b if b is not None else f for b, f in zip(best, found)]
        return [b if b is not None else self._vote(row) for b, row in zip(best, values)]


class Tracer:
    def __init__(self, identify: Identifier):
        self.identify = identify
        self.fits = 0
        self.checks = 0
        self.rows = Counter()
        self.events = Counter()
        self.examples = []
        self.seen = set()

    def on_fit(self, model, X, kind):
        ids = self.identify(X)
        self.fits += 1
        self.rows["train"] += len(ids)
        self.rows["train_unmatched"] += sum(i is None for i in ids)
        known = [i for i in ids if i is not None]
        if len({d for d, _, _ in known}) > 1:
            self.events["mixed_domain_fit"] += 1
            self._example("mixed_domain_fit", kind, known[:3])
        model.__dict__["_trace_train"] = ({s for _, s, _ in known if s is not None}, {(d, g) for d, _, g in known})

    def on_predict(self, model, X, kind):
        train = model.__dict__.get("_trace_train")
        if train is None:
            self.events["predict_without_traced_fit"] += 1
            return
        key = (id(model), getattr(X, "shape", None), hash(np.asarray(X, float).tobytes()))
        if key in self.seen:
            return
        self.seen.add(key)
        ids = self.identify(X)
        self.checks += 1
        self.rows["test"] += len(ids)
        self.rows["test_unmatched"] += sum(i is None for i in ids)
        samples, groups = train
        known = [i for i in ids if i is not None]
        if any(s in samples for _, s, _ in known):
            self.events["predicted_a_training_sample"] += 1
            self._example("predicted_a_training_sample", kind, [i for i in known if i[1] in samples][:3])
        if any((d, g) in groups for d, _, g in known):
            self.events["predicted_a_training_group"] += 1
            self._example("predicted_a_training_group", kind, [i for i in known if (i[0], i[2]) in groups][:3])

    def _example(self, event, kind, rows):
        if len(self.examples) < 10:
            self.examples.append({"event": event, "model": kind, "rows": [list(map(str, r)) for r in rows]})

    def report(self, script):
        total = self.rows["train"] + self.rows["test"]
        unmatched = self.rows["train_unmatched"] + self.rows["test_unmatched"]
        return {"script": script, "fits": self.fits, "prediction_checks": self.checks, "rows": dict(self.rows),
                "unmatched_share": unmatched / total if total else 0.0, "events": dict(self.events),
                "examples": self.examples}


def install(tracer: Tracer, results_root: Path):
    import common.release_data as release_data
    import flowpcn.gpr as gpr_module
    from sklearn.pipeline import Pipeline

    original_for_analysis = release_data.ResultDirectories.for_analysis.__func__
    release_data.ResultDirectories.for_analysis = classmethod(
        lambda cls, name, root=None: original_for_analysis(cls, name, results_root))

    pipeline_fit, pipeline_predict = Pipeline.fit, Pipeline.predict

    def fit(self, X, y=None, **kwargs):
        tracer.on_fit(self, X, "gpr")
        return pipeline_fit(self, X, y, **kwargs)

    def predict(self, X, *args, **kwargs):
        tracer.on_predict(self, X, "gpr")
        return pipeline_predict(self, X, *args, **kwargs)

    Pipeline.fit, Pipeline.predict = fit, predict
    predict_gpr = gpr_module.predict_gpr

    def traced_predict_gpr(model, X):
        tracer.on_predict(model, X, "gpr")
        return predict_gpr(model, X)

    gpr_module.predict_gpr = traced_predict_gpr

    try:
        from epicl import EpICLRegressor
    except ImportError:
        return
    epicl_fit = EpICLRegressor.fit

    def traced_epicl_fit(self, X, y, *args, **kwargs):
        tracer.on_fit(self, X, "epicl")
        return epicl_fit(self, X, y, *args, **kwargs)

    EpICLRegressor.fit = traced_epicl_fit
    for name in [n for n in dir(EpICLRegressor) if n.startswith("predict") or n == "joint_logpdf"]:
        method = getattr(EpICLRegressor, name)

        def traced(self, X, *args, _method=method, **kwargs):
            tracer.on_predict(self, X, "epicl")
            return _method(self, X, *args, **kwargs)

        setattr(EpICLRegressor, name, traced)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script")
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    from common.release_data import CONFIG, load_flask, load_reactor
    from flowpcn.cohorts import flask_cohort, reactor_cohort

    config = json.loads((CONFIG / "gpr.json").read_text(encoding="utf-8"))
    flask = flask_cohort(load_flask(), config)[0]
    reactor = reactor_cohort(load_reactor(), config)[0]
    blocks = {k: config[k] for k in ("scatter", "dna", "biomass", "flask_context", "reactor_process")}
    feature_lists = [blocks["dna"], blocks["scatter"] + blocks["dna"],
                     blocks["scatter"] + blocks["dna"] + blocks["biomass"],
                     blocks["scatter"] + blocks["dna"] + blocks["biomass"] + blocks["flask_context"],
                     blocks["scatter"] + blocks["dna"] + blocks["biomass"] + blocks["reactor_process"]]
    tracer = Tracer(Identifier({"flask": flask, "reactor": reactor}, feature_lists))
    install(tracer, args.results_root.resolve())

    script = (CODE_ROOT / args.script).resolve()
    sys.argv = [str(script)]
    runpy.run_path(str(script), run_name="__main__")
    args.report.write_text(json.dumps(tracer.report(args.script), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
