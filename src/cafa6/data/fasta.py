"""The one FASTA reader and accession rule (UniProt headers ``>sp|ACCESSION|NAME ...``)."""
from __future__ import annotations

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


def iter_fasta(path) -> Iterator[tuple[str, str]]:
    """Yield ``(accession, sequence)`` in file order; blank lines are ignored."""
    acc, chunks = None, []
    with Path(path).open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if acc is not None:
                    yield acc, "".join(chunks)
                acc, chunks = accession(line), []
            elif line:
                chunks.append(line)
    if acc is not None:
        yield acc, "".join(chunks)
