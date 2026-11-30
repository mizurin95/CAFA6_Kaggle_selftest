"""Integration smoke test of the whole submission chain on ~50 synthetic proteins (ticket 20, US1).

Real: DIAMOND (per-fold validation hits and the Test superset search, self hits dropped), MLP training
(out-of-fold and final), pooled blend-weight search (`fit_final`), the ensemble predictor, the Submission
writer and `validate_submission`.  Stand-in: precomputed fake embeddings replace ProtT5.  LIMITATION: real
ProtT5 extraction is NOT exercised here (tests/prott5 and tests/embeddings cover the extractor).

Synthetic world: 8 sequence families x 5 Train proteins (one per fold), plus 10 Test-only proteins: 8 mutated
family members (DIAMOND hits) and 2 random sequences (no hit, so the MLP alone must answer).  Every Aspect has
a family term (sequence AND embedding carry it) and a trait term (only the embedding carries it), so both the
Homology transfer and the MLP matter.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph
from cafa6.ensemble.fit_final import pooled_weights, train_mlp
from cafa6.ensemble.oof import build_oof
from cafa6.ensemble.predictor import MlpPredictor
from cafa6.experiments.baseline import load_folds
from cafa6.homology.runner import HomologyConfig, run_homology
from cafa6.submission.__main__ import main as submission_main
from cafa6.submission.validator import validate_submission
from cafa6.data import build_label_sets, load_annotations, read_fasta_dict
from cafa6.metric import load_ia
from cafa6.testsuperset import embedding_lookup, run_homology as run_test_homology

pytestmark = pytest.mark.integration

AA = "ACDEFGHIKLMNPQRSTVWY"
ROOT = {"BP": "GO:0008150", "MF": "GO:0003674", "CC": "GO:0005575"}
NS = {"BP": "biological_process", "MF": "molecular_function", "CC": "cellular_component"}
LETTER = {"BP": "P", "MF": "F", "CC": "C"}
N_FAMILIES, PER_FAMILY, DIM = 8, 5, 16
NO_HIT = ["N1", "N2"]


@pytest.fixture(autouse=True)
def require_diamond():
    if shutil.which("diamond"):
        return
    if os.path.exists("/.dockerenv"):
        pytest.fail("diamond is missing inside the container: the image must provide it")
    pytest.skip("diamond is not installed outside the Docker image")


def _mutate(seq, rate, rng):
    return "".join(rng.choice(list(AA)) if rng.random() < rate else c for c in seq)


def build_world(tmp_path):
    """Write Data/, folds.tsv and the fake embedding directories; return (data_dir, folds_file, emb dirs, ids)."""
    rng = np.random.default_rng(0)
    data = tmp_path / "Data"
    (data / "Train").mkdir(parents=True)
    (data / "Test").mkdir()
    terms = {(a, kind): f"GO:{i + 1:07d}" for i, (a, kind) in enumerate((a, k) for a in ROOT for k in ("fam0", "fam1", "trait"))}
    obo = ["format-version: 1.2", ""]
    for a, r in ROOT.items():
        obo += ["[Term]", f"id: {r}", f"name: {a} root", f"namespace: {NS[a]}", ""]
    for (a, kind), t in terms.items():
        obo += ["[Term]", f"id: {t}", f"name: {a} {kind}", f"namespace: {NS[a]}", f"is_a: {ROOT[a]}", ""]
    (data / "Train" / "go-basic.obo").write_text("\n".join(obo))
    (data / "IA.tsv").write_text("".join(f"{t}\t{1.0 + i % 3}\n" for i, t in enumerate(list(ROOT.values()) + list(terms.values()))))

    base = [("".join(rng.choice(list(AA), size=150))) for _ in range(N_FAMILIES)]
    centroid = rng.normal(size=(N_FAMILIES, DIM))
    seqs, emb, rows, folds = {}, {}, [], {}
    trait_dim = {a: 10 + i for i, a in enumerate(ROOT)}  # embedding dims 10..12 carry the traits

    def add(pid, fam, seq, trait_bits, train):
        seqs[pid] = seq
        v = centroid[fam] + 0.1 * rng.normal(size=DIM)
        v[10:13] = 0.0
        for a, bit in trait_bits.items():
            v[trait_dim[a]] = 3.0 if bit else -3.0
        emb[pid] = v.astype(np.float32)
        if train:
            for a in ROOT:
                rows.append((pid, terms[(a, f"fam{fam % 2}")], LETTER[a]))
                if trait_bits[a]:
                    rows.append((pid, terms[(a, "trait")], LETTER[a]))

    for fam in range(N_FAMILIES):
        for m in range(PER_FAMILY):
            pid = f"F{fam}M{m}"
            add(pid, fam, _mutate(base[fam], 0.15, rng), {a: bool(rng.integers(2)) for a in ROOT}, True)
            folds[pid] = m
    train_ids = list(seqs)
    for fam in range(N_FAMILIES):
        add(f"T{fam}", fam, _mutate(base[fam], 0.15, rng), {a: bool(rng.integers(2)) for a in ROOT}, False)
    for pid in NO_HIT:
        add(pid, int(rng.integers(N_FAMILIES)), "".join(rng.choice(list(AA), size=150)), {a: bool(rng.integers(2)) for a in ROOT}, False)
    test_ids = list(seqs)

    def fasta(path, ids):
        path.write_text("".join(f">sp|{p}|{p}_SYN\n{seqs[p]}\n" for p in ids))

    fasta(data / "Train" / "train_sequences.fasta", train_ids)
    fasta(data / "Test" / "testsuperset.fasta", test_ids)
    pd.DataFrame(rows, columns=["EntryID", "term", "aspect"]).to_csv(data / "Train" / "train_terms.tsv", sep="\t", index=False)
    folds_file = tmp_path / "folds.tsv"
    folds_file.write_text("protein\tfold\n" + "".join(f"sp|{p}|{p}_SYN\t{f}\n" for p, f in folds.items()))
    dirs = {}
    for name, ids in (("train", train_ids), ("test", test_ids)):
        d = tmp_path / f"emb_{name}"
        d.mkdir()
        (d / "ids.txt").write_text("\n".join(ids))
        np.save(d / "embeddings.npy", np.stack([emb[p] for p in ids]).astype(np.float16))
        dirs[name] = d
    return data, folds_file, dirs, train_ids, test_ids


def test_submission_chain_on_synthetic_proteins(tmp_path):
    data, folds_file, emb, train_ids, test_ids = build_world(tmp_path)
    assert len(test_ids) == 50
    art = tmp_path / "artifacts"
    k = {"MF": 3, "BP": 3, "CC": 3}

    # Validation side: per-fold DIAMOND hits (database = other folds), out-of-fold MLPs, pooled blend weights.
    graph = GoGraph.from_obo(data / "Train" / "go-basic.obo")
    ann = load_annotations(data / "Train" / "train_terms.tsv")
    labels = build_label_sets(ann, graph)
    run_homology(ann, labels, load_folds(folds_file), read_fasta_dict(data / "Train" / "train_sequences.fasta"), graph,
                 load_ia(data / "IA.tsv"), HomologyConfig(threads=1), workdir=tmp_path / "dm", hits_dir=art / "homology", bins=False)
    build_oof(emb["train"], "syn", art / "ensemble" / "oof", data, folds_file, art / "training", art / "runs.jsonl",
              k=k, epochs=15, device="cpu", git_commit="test")
    weights = pooled_weights(["syn"], data, folds_file, art / "homology", art / "ensemble" / "oof", per_fold=8)
    weights_path = art / "ensemble" / "weights_syn.json"
    import json
    weights_path.write_text(json.dumps(weights))

    # Final side: MLP on all Train proteins, Test superset DIAMOND with self hits dropped, then the submission CLI.
    model = train_mlp(emb["train"], "syn", art / "ensemble" / "models", data, folds_file, device="cpu", k=k)
    seqs = {**read_fasta_dict(data / "Train" / "train_sequences.fasta"), **read_fasta_dict(data / "Test" / "testsuperset.fasta")}
    stats = run_test_homology(seqs, sorted(train_ids), sorted(test_ids), tmp_path / "dt", art / "hits.tsv.gz", threads=1)
    hits = pd.read_csv(art / "hits.tsv.gz", sep="\t")
    assert stats["self_hit_rows"] > 0 and not (hits["query"] == hits["subject"]).any()
    with_hit = set(hits["query"])
    assert {f"T{f}" for f in range(N_FAMILIES)} <= with_hit and not (set(NO_HIT) & with_hit)

    cfg = {"seed": 0, "max_terms": 1500, "predictor": {"hits": str(art / "hits.tsv.gz"), "weights": str(weights_path),
           "models": {"syn": str(model)}, "embeddings": {"syn": str(emb["test"])}, "device": "cpu"}}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    out = tmp_path / "submission.tsv"
    code = submission_main(["--data-dir", str(data), "--output", str(out), "--config", str(tmp_path / "cfg.json"),
                            "--predictor", "cafa6.testsuperset:build_ensemble_predictor"])
    assert code == 0  # the CLI ran validate_submission on the file it wrote

    sub = pd.read_csv(out, sep="\t", header=None, names=["protein", "term", "confidence"])
    assert set(sub["protein"]) == set(test_ids)  # every Test superset protein, with and without hits
    assert not validate_submission(out, graph, test_ids, 1500)

    # A protein without any hit falls back to the MLP alone (blend rule): its Confidence is the MLP's, not shrunk.
    from cafa6.testsuperset import build_ensemble_predictor
    ens = build_ensemble_predictor(data, cfg["predictor"])
    mlp = MlpPredictor.load(model, embedding_lookup(emb["test"]), device="cpu")
    got = ens.predict(NO_HIT)
    checked = 0
    for aspect, w in weights.items():
        if w["mlp"]["syn"] <= 0:
            continue
        ref = mlp.predict_aspect(NO_HIT, aspect, 0.005).set_index(["protein", "term"])["confidence"]
        mine = got[got["term"].map(graph.aspect) == aspect].set_index(["protein", "term"])["confidence"]
        assert len(ref) and mine.sort_index().to_numpy() == pytest.approx(ref.sort_index().to_numpy(), abs=1e-6)
        checked += 1
    assert checked, "the pooled weights gave the MLP no weight in any Aspect"
