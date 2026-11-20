"""Data loading, GO graph and Label propagation (ticket 01)."""
from .annotations import build_label_sets, load_annotations, load_train_protein_ids
from .go_graph import ASPECT_ROOTS, PROPAGATION_RELATIONS, GoGraph

__all__ = [
    "ASPECT_ROOTS",
    "PROPAGATION_RELATIONS",
    "GoGraph",
    "build_label_sets",
    "load_annotations",
    "load_train_protein_ids",
]
