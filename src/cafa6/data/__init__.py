"""Data loading, GO graph and Label propagation (ticket 01)."""
from .annotations import build_label_sets, load_annotations, load_train_protein_ids
from .fasta import accession, header_token, iter_fasta, read_fasta, read_fasta_dict
from .go_graph import ASPECT_ROOTS, ASPECTS, PROPAGATION_RELATIONS, GoGraph

__all__ = [
    "ASPECTS",
    "accession",
    "header_token",
    "iter_fasta",
    "read_fasta",
    "read_fasta_dict",
    "ASPECT_ROOTS",
    "PROPAGATION_RELATIONS",
    "GoGraph",
    "build_label_sets",
    "load_annotations",
    "load_train_protein_ids",
]
