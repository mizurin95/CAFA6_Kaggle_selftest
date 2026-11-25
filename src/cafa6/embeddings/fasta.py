"""FASTA reader for UniProt-style headers; parsing lives in `cafa6.data.fasta`."""
from itertools import islice

from cafa6.data.fasta import accession, iter_fasta

__all__ = ["accession", "read_fasta"]


def read_fasta(path, limit: int | None = None) -> list[tuple[str, str]]:
    """Return ``[(accession, sequence), ...]`` in file order (first `limit` records if given)."""
    return list(islice(iter_fasta(path), limit or None))
