"""Ticket 14 helpers: self-hit removal, embedding lookup, predictor factory hook of the submission CLI."""
import numpy as np
import pandas as pd

from cafa6.submission.__main__ import main as submission_main
from cafa6.testsuperset import drop_self_hits, embedding_lookup


def hits(rows):
    return pd.DataFrame(rows, columns=["query", "subject", "pident", "bitscore"])


def test_drop_self_hits_removes_only_query_equal_subject():
    h = hits([("A", "A", 100, 900), ("A", "B", 60, 200), ("B", "A", 60, 190), ("C", "C", 100, 500)])
    out = drop_self_hits(h)
    assert list(zip(out["query"], out["subject"])) == [("A", "B"), ("B", "A")]  # C had only its self hit


def test_drop_self_hits_keeps_best_n_by_bitscore_per_query():
    rows = [("A", "A", 100, 999)] + [("A", f"S{i}", 50, 100 + i) for i in range(6)] + [("B", "S0", 40, 80)]
    out = drop_self_hits(hits(rows), keep=3)
    assert list(out[out["query"] == "A"]["subject"]) == ["S5", "S4", "S3"]
    assert len(out[out["query"] == "B"]) == 1


def test_drop_self_hits_keeps_exact_duplicates_under_other_accessions():
    out = drop_self_hits(hits([("A", "A", 100, 900), ("A", "A2", 100, 900)]))
    assert list(out["subject"]) == ["A2"]


def test_drop_self_hits_on_empty_input():
    assert len(drop_self_hits(hits([]))) == 0


def test_embedding_lookup_returns_rows_in_requested_order(tmp_path):
    x = np.arange(12, dtype=np.float16).reshape(4, 3)
    np.save(tmp_path / "embeddings.npy", x)
    (tmp_path / "ids.txt").write_text("\n".join(["P1", "P2", "P3", "P4"]))
    out = embedding_lookup(tmp_path)(["P3", "P1"])
    assert out.dtype == np.float32 and out.tolist() == [[6, 7, 8], [0, 1, 2]]


def test_submission_cli_builds_predictor_from_factory_and_validates(tmp_path):
    """--predictor MODULE:FACTORY plumbing, end to end on a tiny data dir (factory gets the 'predictor' config)."""
    data = tmp_path / "Data"
    (data / "Train").mkdir(parents=True)
    (data / "Test").mkdir()
    (data / "Train" / "go-basic.obo").write_text(
        "format-version: 1.2\n\n[Term]\nid: GO:0003674\nname: mf\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0000001\nname: a\nnamespace: molecular_function\nis_a: GO:0003674\n")
    (data / "Train" / "train_terms.tsv").write_text("EntryID\tterm\taspect\nP1\tGO:0000001\tF\n")
    (data / "Test" / "testsuperset.fasta").write_text(">sp|P1|X\nMKT\n>sp|P2|Y\nMKV\n")
    import cafa6.testsuperset.pipeline as pipe

    class Stub:
        def predict(self, proteins):
            return pd.DataFrame({"protein": list(proteins), "term": "GO:0000001", "confidence": 0.7})

    seen = {}
    pipe.stub_factory = lambda d, cfg: seen.update(cfg) or Stub()
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"seed": 0, "predictor": {"k": 1}}')
    out = tmp_path / "sub.tsv"
    code = submission_main(["--data-dir", str(data), "--output", str(out), "--config", str(cfg),
                            "--predictor", "cafa6.testsuperset.pipeline:stub_factory"])
    assert code == 0 and seen == {"k": 1}
    lines = sorted(out.read_text().split("\n")[:-1])
    assert "P1\tGO:0000001\t0.7" in lines and "P2\tGO:0003674\t0.7" in lines  # propagated to the root
