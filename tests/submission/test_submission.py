"""Submission writer at the Pipeline seam: parse the written file, never inspect internals."""
import os
import re
import subprocess
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import cafa6
from cafa6.data import GoGraph
from cafa6.submission import SubmissionConfig, validate_submission, write_submission

BP_ROOT, MF_ROOT = "GO:0008150", "GO:0003674"
# BP: root <- 1 <- 3 <- 4 ; root <- 2 <- 4 ; MF: root <- 11 <- 12
OBO_TERMS = {
    BP_ROOT: ("biological_process", []),
    "GO:0000001": ("biological_process", [BP_ROOT]),
    "GO:0000002": ("biological_process", [BP_ROOT]),
    "GO:0000003": ("biological_process", ["GO:0000001"]),
    "GO:0000004": ("biological_process", ["GO:0000003", "GO:0000002"]),
    MF_ROOT: ("molecular_function", []),
    "GO:0000011": ("molecular_function", [MF_ROOT]),
    "GO:0000012": ("molecular_function", ["GO:0000011"]),
}
ASPECT_LETTER = {"biological_process": "P", "molecular_function": "F"}
N_TRAIN, N_TEST = 40, 30


def _obo() -> str:
    out = ["format-version: 1.2\n\n"]
    for term, (ns, parents) in OBO_TERMS.items():
        out.append(f"[Term]\nid: {term}\nname: n{term[-4:]}\nnamespace: {ns}\n")
        out += [f"is_a: {p} ! parent\n" for p in parents]
        out.append("\n")
    out.append("[Term]\nid: GO:0000099\nname: dead\nnamespace: biological_process\nis_obsolete: true\n\n")
    return "".join(out)


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("data")
    (d / "Train").mkdir()
    (d / "Test").mkdir()
    (d / "Train" / "go-basic.obo").write_text(_obo())
    rng = np.random.default_rng(7)
    leaves = [t for t in OBO_TERMS if t not in (BP_ROOT, MF_ROOT)]
    rows = ["EntryID\tterm\taspect"]
    for i in range(N_TRAIN):
        for t in rng.choice(leaves, size=int(rng.integers(1, 4)), replace=False):
            rows.append(f"TR{i:03d}\t{t}\t{ASPECT_LETTER[OBO_TERMS[t][0]]}")
    (d / "Train" / "train_terms.tsv").write_text("\n".join(rows) + "\n")
    (d / "Train" / "train_sequences.fasta").write_text("".join(f">TR{i:03d}\nMKV\n" for i in range(N_TRAIN)))
    # Test superset: 10 proteins also in Train, 20 new ones; header = accession + taxon id
    ids = [f"TR{i:03d}" for i in range(10)] + [f"TE{i:03d}" for i in range(N_TEST - 10)]
    (d / "Test" / "testsuperset.fasta").write_text("".join(f">{p} 9606\nMKV\n" for p in ids))
    return d


@pytest.fixture(scope="module")
def graph(data_dir) -> GoGraph:
    return GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")


@pytest.fixture(scope="module")
def test_ids(data_dir) -> set[str]:
    text = (data_dir / "Test" / "testsuperset.fasta").read_text().splitlines()
    return {l[1:].split()[0] for l in text if l.startswith(">")}


def parse(path: Path) -> list[tuple[str, ...]]:
    return [tuple(l.split("\t")) for l in path.read_text().splitlines()]


def run(data_dir, out, **cfg):
    return write_submission(data_dir, out, SubmissionConfig(**cfg))


# ---- file format -----------------------------------------------------------------------

def test_file_has_competition_format(data_dir, graph, test_ids, tmp_path):
    out = tmp_path / "s.tsv"
    run(data_dir, out)
    rows = parse(out)
    assert rows, "tiny dataset must yield predictions"
    assert all(len(r) == 3 for r in rows)  # every line, including the first, is protein/term/confidence
    assert rows[0][1].startswith("GO:")  # no header
    pairs = [(p, t) for p, t, _ in rows]
    assert len(pairs) == len(set(pairs))
    assert {p for p, _, _ in rows} <= test_ids
    assert {t for _, t, _ in rows} <= graph.terms
    for _, _, c in rows:
        assert re.fullmatch(r"(0?\.\d+|1)", c), c  # plain decimal: no NaN/Inf/exponent
        assert 0 < float(c) <= 1
        assert len(Decimal(c).normalize().as_tuple().digits) <= 3
    assert validate_submission(out, graph, test_ids) == []


def test_parent_confidence_at_least_child_in_file(data_dir, graph, tmp_path):
    out = tmp_path / "s.tsv"
    run(data_dir, out)
    per = defaultdict(dict)
    for p, t, c in parse(out):
        per[p][t] = float(c)
    for conf in per.values():
        for t, c in conf.items():
            for anc in graph.ancestors(t):
                assert anc in conf and conf[anc] >= c


def test_at_most_max_terms_per_protein_after_propagation(data_dir, graph, tmp_path):
    out = tmp_path / "s.tsv"
    run(data_dir, out, max_terms=3)
    counts = defaultdict(int)
    per = defaultdict(set)
    for p, t, _ in parse(out):
        counts[p] += 1
        per[p].add(t)
    assert counts and max(counts.values()) <= 3
    for terms in per.values():  # default policy: no kept term lacks an ancestor
        for t in terms:
            assert graph.ancestors(t) <= terms


def test_same_seed_and_config_give_identical_bytes(data_dir, tmp_path):
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    run(data_dir, a, seed=3)
    run(data_dir, b, seed=3)
    assert a.read_bytes() == b.read_bytes()


def test_sharding_does_not_change_the_file(data_dir, tmp_path):
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    run(data_dir, a, shard_proteins=1000)
    run(data_dir, b, shard_proteins=1)
    assert a.read_bytes() == b.read_bytes()


# ---- writer behaviour with a custom predictor --------------------------------------------

class FixedPredictor:
    def __init__(self, rows):
        self.rows = rows

    def predict(self, proteins):
        return pd.DataFrame(self.rows, columns=["protein", "term", "confidence"])


def test_rounding_dropping_and_filtering(data_dir, graph, test_ids, tmp_path):
    out = tmp_path / "s.tsv"
    rows = [
        ("TE000", "GO:0000003", 0.12449),
        ("TE000", "GO:0000004", 1.0),        # ancestors inherit 1.0
        ("TE001", "GO:0000011", 0.0004),     # small but not zero: kept (no floor)
        ("TE002", "GO:0000011", 0.5),
        ("TE002", "GO:9999999", 0.9),        # invalid GO term
        ("NOT_IN_TEST", "GO:0000011", 0.9),  # protein outside the Test superset
    ]
    write_submission(data_dir, out, SubmissionConfig(), predictor=FixedPredictor(rows))
    got = {(p, t): c for p, t, c in parse(out)}
    assert got[("TE000", "GO:0000003")] == "1"
    assert got[("TE000", "GO:0000004")] == "1"
    assert got[("TE001", "GO:0000011")] == "0.0004"
    assert got[("TE002", "GO:0000011")] == "0.5"
    assert {p for p, _ in got} == {"TE000", "TE001", "TE002"}
    assert ("TE002", "GO:9999999") not in got
    assert validate_submission(out, graph, test_ids) == []


def test_rounding_keeps_parent_at_least_child(data_dir, tmp_path):
    out = tmp_path / "s.tsv"
    rows = [("TE000", "GO:0000003", 0.12449), ("TE000", "GO:0000001", 0.1236), ("TE000", "GO:0000002", 0.2)]
    write_submission(data_dir, out, SubmissionConfig(), predictor=FixedPredictor(rows))
    got = {t: float(c) for _, t, c in parse(out)}
    assert got["GO:0000003"] == 0.124 and got["GO:0000001"] == 0.124 and got[BP_ROOT] == 0.2


@pytest.mark.parametrize("raw, text", [
    (0.12449, "0.124"), (0.0123456, "0.0123"), (0.000123456, "0.000123"), (0.0004, "0.0004"),
    (0.00099996, "0.001"), (0.9996, "1"), (0.9994, "0.999"), (0.5, "0.5"), (0.1, "0.1"),
    (1e-7, "0.0000001"), (1.23e-9, "0.00000000123"), (1.0, "1"),
])
def test_writer_rounds_to_three_significant_figures_in_plain_decimals(data_dir, tmp_path, raw, text):
    out = tmp_path / "s.tsv"
    write_submission(data_dir, out, SubmissionConfig(),
                     predictor=FixedPredictor([("TE000", "GO:0000011", raw)]))
    assert {t: c for _, t, c in parse(out)}["GO:0000011"] == text


def test_tiny_values_survive_rounding_and_propagation_stays_monotone(data_dir, graph, test_ids, tmp_path):
    out = tmp_path / "s.tsv"
    rows = [("TE000", "GO:0000003", 0.0004), ("TE000", "GO:0000002", 0.3),
            ("TE000", "GO:0000004", 0.000123456), ("TE001", "GO:0000003", 0.99951),
            ("TE001", "GO:0000001", 0.000999), ("TE002", "GO:0000012", 1.23456e-6)]
    write_submission(data_dir, out, SubmissionConfig(), predictor=FixedPredictor(rows))
    per = defaultdict(dict)
    for p, t, c in parse(out):
        assert 0 < Decimal(c) <= 1
        per[p][t] = Decimal(c)
    assert per["TE000"]["GO:0000004"] == Decimal("0.000123") and per["TE000"]["GO:0000003"] == Decimal("0.0004")
    assert per["TE001"]["GO:0000003"] == 1 and per["TE001"]["GO:0000001"] == 1
    assert per["TE002"]["GO:0000012"] == Decimal("0.00000123")
    for conf in per.values():
        for t, c in conf.items():
            for anc in graph.ancestors(t):
                assert conf[anc] >= c
    assert validate_submission(out, graph, test_ids, check_parent_confidence=True) == []


# ---- validator on hand-written files ------------------------------------------------------

def write(path, lines):
    path.write_text("".join(l + "\n" for l in lines))
    return path


def test_validator_accepts_unsorted_and_text_rows(graph, test_ids, tmp_path):
    f = write(tmp_path / "ok.tsv", [
        "TE000\tGO:0000001\t0.5", "TE001\tGO:0000001\t1", "TE000\tGO:0000002\t0.25",
        'TE000\tText\t0.9\tsome free text, with "quotes"',
    ])
    assert validate_submission(f, graph, test_ids) == []


@pytest.mark.parametrize("conf", ["0.0123", "0.0004", "0.000123", "0.00000123", "0.999", "1", "1.0", "0.5", "0.10", ".5"])
def test_validator_accepts_plain_decimals_with_at_most_three_significant_figures(graph, test_ids, tmp_path, conf):
    f = write(tmp_path / "ok.tsv", [f"TE000\tGO:0000001\t{conf}"])
    assert validate_submission(f, graph, test_ids) == []


@pytest.mark.parametrize("conf", ["0.01234", "0.9996", "0.00012345", "1.00001", "0.0", "0.000", "1e-4", "1.23E-4"])
def test_validator_rejects_more_than_three_significant_figures_zero_and_exponents(graph, test_ids, tmp_path, conf):
    f = write(tmp_path / "bad.tsv", ["TE005\tGO:0000001\t0.5", f"TE000\tGO:0000001\t{conf}"])
    assert validate_submission(f, graph, test_ids)


@pytest.mark.parametrize("line", [
    "protein\tterm\tconfidence",
    "TE000\tGO:0000001\t0",
    "TE000\tGO:0000001\t1.5",
    "TE000\tGO:0000001\t0.1234",
    "TE000\tGO:0000001\tnan",
    "TE000\tGO:0000001\tinf",
    "TE000\tGO:0000001\t1e-3",
    "TE000\tGO:0000001\t-0.5",
    "NOPE\tGO:0000001\t0.5",
    "TE000\tGO:9999999\t0.5",
    "TE000\tGO:0000099\t0.5",
    "TE000 GO:0000001 0.5",
])
def test_validator_rejects_bad_line(graph, test_ids, tmp_path, line):
    f = write(tmp_path / "bad.tsv", ["TE005\tGO:0000001\t0.5", line])
    assert validate_submission(f, graph, test_ids)


def test_validator_rejects_duplicates_even_when_not_adjacent(graph, test_ids, tmp_path):
    f = write(tmp_path / "dup.tsv", ["TE000\tGO:0000001\t0.5", "TE001\tGO:0000001\t0.5", "TE000\tGO:0000001\t0.4"])
    assert any("duplicate" in e for e in validate_submission(f, graph, test_ids))


def test_validator_rejects_too_many_terms_for_one_protein(graph, test_ids, tmp_path):
    f = write(tmp_path / "many.tsv", [f"TE000\t{t}\t0.5" for t in ("GO:0000001", "GO:0000002", "GO:0000003")])
    assert validate_submission(f, graph, test_ids, max_terms=3) == []
    assert any("terms" in e for e in validate_submission(f, graph, test_ids, max_terms=2))


def test_validator_counts_across_chunks(graph, test_ids, tmp_path):
    lines = ["TE000\tGO:0000001\t0.5", "TE001\tGO:0000001\t0.5", "TE000\tGO:0000002\t0.5", "TE000\tGO:0000003\t0.5"]
    f = write(tmp_path / "c.tsv", lines)
    assert any("terms" in e for e in validate_submission(f, graph, test_ids, max_terms=2, chunk_rows=2))


# ---- the single command ---------------------------------------------------------------------

def test_command_line_entry_point(data_dir, graph, test_ids, tmp_path):
    out = tmp_path / "cli.tsv"
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"seed": 5, "max_terms": 4}')
    r = subprocess.run(
        [sys.executable, "-m", "cafa6.submission", "--data-dir", str(data_dir), "--output", str(out),
         "--config", str(cfg)], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(Path(cafa6.__file__).parents[1])})
    assert r.returncode == 0, r.stderr
    assert validate_submission(out, graph, test_ids, max_terms=4) == []
    ref = tmp_path / "ref.tsv"
    run(data_dir, ref, seed=5, max_terms=4)
    assert out.read_bytes() == ref.read_bytes()


def test_written_file_has_parent_confidence_at_least_children(data_dir, graph, test_ids, tmp_path):
    """Raw predictions that violate the invariant (children above parents, several proteins, an
    unrelated MF branch); assert on the lines of the written file, then on the validator."""
    out = tmp_path / "s.tsv"
    rows = [
        ("TE000", "GO:0000004", 0.9), ("TE000", "GO:0000003", 0.2), ("TE000", "GO:0000001", 0.1),
        ("TE000", "GO:0000002", 0.05), ("TE001", "GO:0000012", 0.7), ("TE001", "GO:0000011", 0.3),
        ("TE002", "GO:0000003", 0.456), ("TE002", "GO:0000001", 0.4559),
    ]
    write_submission(data_dir, out, SubmissionConfig(), predictor=FixedPredictor(rows))
    per = defaultdict(dict)
    for line in out.read_text().splitlines():
        p, t, c = line.split("\t")
        per[p][t] = float(c)
    assert set(per) == {"TE000", "TE001", "TE002"}
    n_pairs = 0
    for p, conf in per.items():
        for t, c in conf.items():
            for anc in graph.ancestors(t):
                assert conf[anc] >= c, (p, t, anc)
                n_pairs += 1
    assert n_pairs > 10
    assert per["TE000"]["GO:0000002"] == 0.9  # raised from 0.05 by its descendant GO:0000004
    assert validate_submission(out, graph, test_ids, check_parent_confidence=True) == []


def test_validator_flags_parent_below_child(graph, test_ids, tmp_path):
    bad = write(tmp_path / "bad.tsv", ["TE000\tGO:0000003\t0.5", "TE000\tGO:0000001\t0.4", "TE001\tGO:0000001\t0.1"])
    assert validate_submission(bad, graph, test_ids) == []  # off by default
    assert any("parent" in e for e in validate_submission(bad, graph, test_ids, check_parent_confidence=True))
    # a protein's block split across chunks is still checked as one block
    assert any("parent" in e for e in validate_submission(bad, graph, test_ids, chunk_rows=1, check_parent_confidence=True))
    ok = write(tmp_path / "ok.tsv", ["TE000\tGO:0000003\t0.4", "TE000\tGO:0000001\t0.4", "TE001\tGO:0000001\t0.1"])
    assert validate_submission(ok, graph, test_ids, chunk_rows=1, check_parent_confidence=True) == []
