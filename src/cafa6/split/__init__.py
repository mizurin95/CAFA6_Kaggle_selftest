"""Cluster split of the Train set (ADR 0001).

Public interface:
    cluster_fasta(fasta, workdir, ...)          -> {protein: cluster_id}
    assign_folds(clusters, n_folds, seed)       -> {protein: fold}
    max_cross_fold_identity(fasta, folds, ...)  -> (identity, (a, b))
    build_cluster_split(fasta, out_dir, ...)    -> report dict (also writes folds.tsv, report.json)

LIMITATION: a Cluster split does not remove sequence-similarity leakage
completely. It only guarantees no pair *detected by MMseqs2 above the identity
threshold* crosses folds; remote homologs below the threshold or missed by the
search remain, and it does not simulate the CAFA 6 temporal evaluation (new
Annotation of proteins already in the Train set, e.g. the PK group).
"""
from .cluster_split import (
    LEAKAGE_NOTE,
    assign_folds,
    build_cluster_split,
    cluster_fasta,
    max_cross_fold_identity,
)

__all__ = [
    "LEAKAGE_NOTE",
    "assign_folds",
    "build_cluster_split",
    "cluster_fasta",
    "max_cross_fold_identity",
]
