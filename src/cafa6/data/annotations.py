"""Train set Annotations and Label sets."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .go_graph import GoGraph

_ASPECT_LETTERS = {"P": "BP", "C": "CC", "F": "MF"}


def load_annotations(path: str | Path) -> pd.DataFrame:
    """train_terms.tsv -> DataFrame[protein, term, aspect] with aspect in BP/CC/MF."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    df = df.rename(columns={"EntryID": "protein"})[["protein", "term", "aspect"]]
    df["aspect"] = df["aspect"].map(_ASPECT_LETTERS)
    return df


def load_train_protein_ids(fasta_path: str | Path) -> list[str]:
    """Accessions (UniProt `sp|ACC|NAME` -> ACC, else first token) in FASTA order."""
    ids = []
    with open(fasta_path) as fh:
        for line in fh:
            if line.startswith(">"):
                header = line[1:].split()[0]
                parts = header.split("|")
                ids.append(parts[1] if len(parts) >= 3 else header)
    return ids


def build_label_sets(annotations: pd.DataFrame, graph: GoGraph) -> dict[str, frozenset[str]]:
    """Label propagation: each protein's Annotations plus all is_a/part_of ancestors.

    Raises KeyError if an Annotation term is not a valid GO term in `graph`.
    """
    unknown = set(annotations["term"].unique()) - graph.terms
    if unknown:
        raise KeyError(f"terms not valid in GO graph: {sorted(unknown)[:5]}")
    closure = {t: graph.ancestors(t) | {t} for t in annotations["term"].unique()}
    labels: dict[str, set[str]] = {}
    for protein, term in zip(annotations["protein"], annotations["term"]):
        labels.setdefault(protein, set()).update(closure[term])
    return {p: frozenset(s) for p, s in labels.items()}
