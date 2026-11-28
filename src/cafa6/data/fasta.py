"""The one FASTA reader and accession rule (UniProt headers ``>sp|ACCESSION|NAME ...``)."""
from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Iterator


def accession(header: str) -> str:
    """Accession of a FASTA header, with or without the leading ``>``.

    The first whitespace-delimited token is used; ``sp|ACC|NAME`` (three or more ``|`` parts) gives
    ``ACC``, anything else (e.g. ``TR001``, ``sp|ACC``) is returned unchanged.  Surrounding
    whitespace is ignored; an empty header gives ``""``.
    """
    tokens = header.strip().lstrip(">").split()
    first = tokens[0] if tokens else ""
    parts = first.split("|")
    return parts[1] if len(parts) >= 3 else first


def header_token(header: str) -> str:
    """First whitespace-delimited token of a header without the ``>`` (``sp|ACC|NAME`` stays whole)."""
    tokens = header.strip().lstrip(">").split()
    return tokens[0] if tokens else ""


def iter_fasta(path, key=accession) -> Iterator[tuple[str, str]]:
    """Yield ``(id, sequence)`` in file order; blank lines are ignored.

    `key` maps a header line to the id: `accession` (default) or `header_token` (the whole
    ``sp|ACC|NAME`` token, as the Cluster split names proteins).
    """
    acc, chunks = None, []
    with Path(path).open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if acc is not None:
                    yield acc, "".join(chunks)
                acc, chunks = key(line), []
            elif line:
                chunks.append(line)
    if acc is not None:
        yield acc, "".join(chunks)


def read_fasta(path, limit: int | None = None) -> list[tuple[str, str]]:
    """``[(accession, sequence), ...]`` in file order (first `limit` records if given)."""
    return list(islice(iter_fasta(path), limit or None))


def read_fasta_dict(path) -> dict[str, str]:
    """accession -> sequence; a repeated accession keeps its last sequence."""
    return dict(iter_fasta(path))
