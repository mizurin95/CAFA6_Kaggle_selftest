"""Cluster split behaviour, tested at the public seam of ``cafa6.split``.

Synthetic FASTA: protein families are one random root sequence plus
near-identical variants (~5% substitutions); different families are
unrelated random sequences, so clusters are known by construction.
"""
import json
import random
import shutil

import pytest

from cafa6.split import (
    assign_folds,
    build_cluster_split,
    cluster_fasta,
    max_cross_fold_identity,
)

pytestmark = pytest.mark.skipif(shutil.which("mmseqs") is None, reason="mmseqs not on PATH")

AA = "ACDEFGHIKLMNPQRSTVWY"


def _variant(root, rng, rate=0.05):
    return "".join(rng.choice(AA) if rng.random() < rate else c for c in root)


def make_families(n_families=12, members=4, length=180, seed=1):
    """Return ({protein: sequence}, {protein: family}) for synthetic families."""
    rng = random.Random(seed)
    seqs, fam = {}, {}
    for f in range(n_families):
        root = "".join(rng.choice(AA) for _ in range(length))
        for m in range(members):
            pid = f"P{f:02d}_{m}"
            seqs[pid] = root if m == 0 else _variant(root, rng)
            fam[pid] = f
    return seqs, fam


def write_fasta(path, seqs):
    path.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))
    return path


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    seqs, fam = make_families()
    fasta = write_fasta(tmp_path_factory.mktemp("fa") / "train.fasta", seqs)
    return fasta, seqs, fam


def test_cluster_fasta_groups_homologs_and_separates_unrelated(synthetic, tmp_path):
    fasta, seqs, fam = synthetic
    clusters = cluster_fasta(fasta, tmp_path, min_seq_id=0.5, coverage=0.8)
    assert set(clusters) == set(seqs)  # every protein clustered
    for a in seqs:
        for b in seqs:
            assert (clusters[a] == clusters[b]) == (fam[a] == fam[b])


def test_assign_folds_never_splits_a_cluster_and_covers_everyone():
    clusters = {f"p{i}": f"c{i // 3}" for i in range(60)}  # 20 clusters of 3
    folds = assign_folds(clusters, n_folds=5, seed=0)
    assert set(folds) == set(clusters)
    assert set(folds.values()) == set(range(5))
    by_cluster = {}
    for p, c in clusters.items():
        by_cluster.setdefault(c, set()).add(folds[p])
    assert all(len(v) == 1 for v in by_cluster.values())


def test_assign_folds_balances_uneven_clusters():
    sizes = [50, 30, 20, 20, 10, 10, 5, 5, 5, 5, 1, 1, 1, 1, 1, 1]
    clusters = {f"c{i}_{j}": f"c{i}" for i, s in enumerate(sizes) for j in range(s)}
    folds = assign_folds(clusters, n_folds=4, seed=3)
    counts = [list(folds.values()).count(k) for k in range(4)]
    assert max(counts) - min(counts) <= max(sizes) // 2


def test_assign_folds_deterministic_for_fixed_seed():
    clusters = {f"p{i}": f"c{i % 17}" for i in range(100)}
    assert assign_folds(clusters, 5, seed=7) == assign_folds(dict(reversed(clusters.items())), 5, seed=7)


def test_max_cross_fold_identity_detects_similar_proteins_in_different_folds(synthetic, tmp_path):
    fasta, seqs, fam = synthetic
    split_family = {p: (0 if p.endswith("_0") else 1) for p in seqs}  # separates homologs
    ident, pair = max_cross_fold_identity(fasta, split_family, tmp_path, floor=0.3)
    assert ident > 0.8
    assert split_family[pair[0]] != split_family[pair[1]]
    clean = {p: fam[p] % 3 for p in seqs}  # whole families together
    ident, _ = max_cross_fold_identity(fasta, clean, tmp_path / "clean", floor=0.3)
    assert ident < 0.5


def test_build_cluster_split_end_to_end(synthetic, tmp_path):
    fasta, seqs, fam = synthetic
    report = build_cluster_split(fasta, tmp_path, n_folds=3, seed=0, min_seq_id=0.5)
    rows = [l.split("\t") for l in (tmp_path / "folds.tsv").read_text().splitlines()[1:]]
    folds = {p: int(f) for p, f in rows}
    assert set(folds) == set(seqs)
    for a in seqs:
        for b in seqs:
            if fam[a] == fam[b]:
                assert folds[a] == folds[b]
    assert report["passed"] is True
    assert report["max_cross_fold_identity"] < report["threshold"]
    assert sum(report["fold_sizes"]) == len(seqs)
    assert report["n_clusters"] == len(set(fam.values()))
    assert "leakage" in report["note"].lower()
    assert json.loads((tmp_path / "report.json").read_text())["fold_sizes"] == report["fold_sizes"]


def test_build_cluster_split_deterministic(synthetic, tmp_path):
    fasta, _, _ = synthetic
    build_cluster_split(fasta, tmp_path / "a", n_folds=3, seed=5)
    build_cluster_split(fasta, tmp_path / "b", n_folds=3, seed=5)
    assert (tmp_path / "a/folds.tsv").read_bytes() == (tmp_path / "b/folds.tsv").read_bytes()


def test_cross_cluster_links_are_merged(tmp_path):
    """A pair above threshold must never be separated, even if clustering put them apart."""
    rng = random.Random(9)
    root = "".join(rng.choice(AA) for _ in range(200))
    seqs = {"A": root, "B": _variant(root, rng, 0.1), "C": _variant(root, rng, 0.1)}
    seqs.update({f"X{i}": "".join(rng.choice(AA) for _ in range(200)) for i in range(6)})
    fasta = write_fasta(tmp_path / "t.fasta", seqs)
    report = build_cluster_split(fasta, tmp_path / "o", n_folds=3, seed=0, min_seq_id=0.5)
    assert report["passed"]


def test_uniprot_style_headers_survive_the_round_trip(tmp_path):
    seqs, fam = make_families(n_families=4, members=3)
    renamed = {f"sp|{k}|{k}_HUMAN Some description OS=x": v for k, v in seqs.items()}
    fasta = write_fasta(tmp_path / "u.fasta", renamed)
    report = build_cluster_split(fasta, tmp_path / "o", n_folds=2, seed=0)
    lines = (tmp_path / "o/folds.tsv").read_text().splitlines()[1:]
    assert {l.split("\t")[0] for l in lines} == {k.split()[0] for k in renamed}
    assert report["n_clusters"] == 4
