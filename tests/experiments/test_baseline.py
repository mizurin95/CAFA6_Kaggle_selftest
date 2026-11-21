"""Experiment runner at its public seam: fold loop, log records, reproducibility."""
import json

import pandas as pd

from cafa6.data import GoGraph
from cafa6.experiments import ExperimentConfig, append_record, run_cross_validation, run_experiment
from cafa6.submission import FrequencyPriorPredictor

ROOT = "GO:0008150"
TERMS = [f"GO:{i:07d}" for i in range(1, 7)]
GRAPH = GoGraph(
    {ROOT: frozenset(), **{t: frozenset({ROOT}) for t in TERMS}},
    {ROOT: "BP", **{t: "BP" for t in TERMS}},
)
IA = {ROOT: 0.0, **{t: 1.0 + i for i, t in enumerate(TERMS)}}
PROTEINS = [f"P{i:02d}" for i in range(10)]
FOLDS = {p: i % 5 for i, p in enumerate(PROTEINS)}


def _annotations() -> pd.DataFrame:
    rows = []
    for i, p in enumerate(PROTEINS):
        for t in TERMS[: 2 + i % 4]:
            rows.append((p, t, "BP"))
    return pd.DataFrame(rows, columns=["protein", "term", "aspect"])


def _labels(ann):
    return {p: frozenset(g["term"]) | {ROOT} for p, g in ann.groupby("protein")}


def test_fold_loop_never_trains_on_validation_fold():
    seen = []

    def factory(train_labels, seed, top_terms):
        seen.append(set(train_labels))
        return FrequencyPriorPredictor(train_labels, seed, top_terms)

    ann = _annotations()
    run_cross_validation(ann, _labels(ann), FOLDS, GRAPH, IA, ExperimentConfig(), factory)
    assert len(seen) == 5
    for k, train in enumerate(seen):
        assert train == {p for p in PROTEINS if FOLDS[p] != k}


def test_record_is_complete_and_scores_in_unit_interval():
    ann = _annotations()
    rec = run_cross_validation(ann, _labels(ann), FOLDS, GRAPH, IA, ExperimentConfig(seed=3))
    assert rec["config"]["seed"] == 3 and rec["n_folds"] == 5
    assert rec["terms_dropped_by_cap"] == 0
    for avg in ("macro", "micro"):
        f = rec["results"][avg]["fmax"]
        assert 0 < f["BP"] <= 1
        assert set(f) == {"MF", "BP", "CC"}
        assert len(rec["results"][avg]["per_fold"]) == 5


def test_cap_removals_are_counted():
    ann = _annotations()
    rec = run_cross_validation(ann, _labels(ann), FOLDS, GRAPH, IA, ExperimentConfig(max_terms=3))
    assert rec["terms_dropped_by_cap"] > 0


def test_same_seed_same_result():
    ann = _annotations()
    a = run_cross_validation(ann, _labels(ann), FOLDS, GRAPH, IA, ExperimentConfig(seed=1))
    b = run_cross_validation(ann, _labels(ann), FOLDS, GRAPH, IA, ExperimentConfig(seed=1))
    assert json.dumps(a["results"]) == json.dumps(b["results"])
    assert a["terms_dropped_by_cap"] == b["terms_dropped_by_cap"]


def test_runs_are_appended_with_full_records(tmp_path):
    data = tmp_path / "Data"
    (data / "Train").mkdir(parents=True)
    obo = ["format-version: 1.2\n\n"]
    for t in [ROOT, *TERMS]:
        obo.append(f"[Term]\nid: {t}\nname: n\nnamespace: biological_process\n")
        if t != ROOT:
            obo.append(f"is_a: {ROOT} ! r\n")
        obo.append("\n")
    (data / "Train" / "go-basic.obo").write_text("".join(obo))
    _annotations().assign(aspect="P").rename(columns={"protein": "EntryID"}).to_csv(
        data / "Train" / "train_terms.tsv", sep="\t", index=False)
    (data / "IA.tsv").write_text("".join(f"{t}\t{w}\n" for t, w in IA.items()))
    folds = tmp_path / "folds.tsv"
    folds.write_text("protein\tfold\n" + "".join(f"sp|{p}|{p}_X\t{k}\n" for p, k in FOLDS.items()))
    log = tmp_path / "exp" / "runs.jsonl"
    for _ in range(2):
        run_experiment(data, folds, log, ExperimentConfig(), git_commit="abc123")
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == 2
    for r in recs:
        for key in ("git_commit", "config", "seed", "fold_scheme", "metric_averaging", "results",
                    "runtime_seconds", "terms_dropped_by_cap", "validation_kind"):
            assert key in r
        assert r["git_commit"] == "abc123" and r["validation_kind"].startswith("internal NK-style")
    assert recs[0]["results"] == recs[1]["results"]


def test_append_record_only_appends(tmp_path):
    p = tmp_path / "l.jsonl"
    append_record(p, {"a": 1})
    append_record(p, {"a": 2})
    assert [json.loads(x)["a"] for x in p.read_text().splitlines()] == [1, 2]
