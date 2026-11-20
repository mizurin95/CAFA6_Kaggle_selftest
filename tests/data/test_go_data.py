"""Behaviour of Data loading, GO graph and Label propagation via the public interface."""
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from cafa6.data import (
    ASPECT_ROOTS,
    GoGraph,
    build_label_sets,
    load_annotations,
    load_train_protein_ids,
)

OBO = textwrap.dedent("""\
    format-version: 1.2

    [Term]
    id: GO:0008150
    name: biological_process
    namespace: biological_process

    [Term]
    id: GO:0000001
    name: a
    namespace: biological_process
    is_a: GO:0008150 ! biological_process

    [Term]
    id: GO:0000002
    name: b
    namespace: biological_process
    is_a: GO:0000001 ! a
    relationship: part_of GO:0000003 ! c

    [Term]
    id: GO:0000003
    name: c
    namespace: biological_process
    is_a: GO:0008150 ! biological_process

    [Term]
    id: GO:0000004
    name: regulated, must not propagate
    namespace: biological_process
    is_a: GO:0008150 ! biological_process
    relationship: regulates GO:0000001 ! a
    relationship: positively_regulates GO:0000003 ! c

    [Term]
    id: GO:0005575
    name: cellular_component
    namespace: cellular_component

    [Term]
    id: GO:0003674
    name: molecular_function
    namespace: molecular_function

    [Term]
    id: GO:0000009
    name: gone
    namespace: molecular_function
    is_obsolete: true

    [Typedef]
    id: part_of
    name: part of
    """)


@pytest.fixture
def graph(tmp_path):
    p = tmp_path / "go.obo"
    p.write_text(OBO)
    return GoGraph.from_obo(p)


def test_ancestors_follow_is_a_and_part_of_only(graph):
    assert graph.ancestors("GO:0000002") == {"GO:0000001", "GO:0000003", "GO:0008150"}
    # regulates / positively_regulates edges are ignored
    assert graph.ancestors("GO:0000004") == {"GO:0008150"}
    assert graph.ancestors("GO:0008150") == frozenset()


def test_aspect_lookup_and_roots(graph):
    assert graph.aspect("GO:0000002") == "BP"
    assert graph.aspect("GO:0005575") == "CC"
    assert graph.aspect("GO:0003674") == "MF"
    assert ASPECT_ROOTS == {"BP": "GO:0008150", "CC": "GO:0005575", "MF": "GO:0003674"}
    assert graph.roots == ASPECT_ROOTS


def test_obsolete_terms_are_not_valid(graph):
    assert "GO:0000009" not in graph
    assert "GO:0000002" in graph
    with pytest.raises(KeyError):
        graph.aspect("GO:0000009")


def test_label_set_contains_annotations_and_all_ancestors(graph):
    ann = pd.DataFrame({"protein": ["P1", "P1", "P2"],
                        "term": ["GO:0000002", "GO:0000004", "GO:0005575"]})
    labels = build_label_sets(ann, graph)
    assert labels["P1"] == {"GO:0000002", "GO:0000001", "GO:0000003",
                            "GO:0000004", "GO:0008150"}
    assert labels["P2"] == {"GO:0005575"}


def test_unknown_term_in_annotations_raises(graph):
    ann = pd.DataFrame({"protein": ["P1"], "term": ["GO:9999999"]})
    with pytest.raises(KeyError):
        build_label_sets(ann, graph)


def test_load_annotations_maps_aspect_letters(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("EntryID\tterm\taspect\nP1\tGO:0000001\tP\nP1\tGO:0005575\tC\nP2\tGO:0003674\tF\n")
    df = load_annotations(p)
    assert list(df.columns) == ["protein", "term", "aspect"]
    assert df["aspect"].tolist() == ["BP", "CC", "MF"]


def test_train_protein_ids_from_fasta_accession(tmp_path):
    p = tmp_path / "s.fasta"
    p.write_text(">sp|P1|X_HUMAN desc\nMKV\nLL\n>P2\nAA\n")
    assert load_train_protein_ids(p) == ["P1", "P2"]


# ---- real data ----
DATA = Path("/workspace/Data/Train")
real = pytest.mark.skipif(not DATA.exists(), reason="Data/ not mounted")


@real
def test_real_train_set_label_sets_are_closed_and_valid():
    graph = GoGraph.from_obo(DATA / "go-basic.obo")
    ann = load_annotations(DATA / "train_terms.tsv")
    ids = load_train_protein_ids(DATA / "train_sequences.fasta")
    assert len(ids) == 82404
    labels = build_label_sets(ann, graph)
    assert set(ids) <= set(labels)          # every Train protein has a Label set
    assert graph.roots == {"BP": "GO:0008150", "CC": "GO:0005575", "MF": "GO:0003674"}
    for protein, terms in ann.groupby("protein")["term"]:
        ls = labels[protein]
        for t in set(terms):
            assert t in ls and graph.ancestors(t) <= ls
    # annotation aspect letter agrees with the graph; every aspect root present
    assert (ann["term"].map(graph.aspect) == ann["aspect"]).all()
    for protein, ls in labels.items():
        aspects = {graph.aspect(t) for t in ls}
        assert all(ASPECT_ROOTS[a] in ls for a in aspects)
        assert all(t in graph for t in ls)
