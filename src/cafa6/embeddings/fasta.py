"""Minimal FASTA reader for UniProt-style headers (``>sp|ACCESSION|NAME ...``)."""
from pathlib import Path


def _accession(header: str) -> str:
    first = header[1:].split()[0]
    parts = first.split("|")
    return parts[1] if len(parts) >= 3 else first


def read_fasta(path, limit: int | None = None) -> list[tuple[str, str]]:
    """Return ``[(accession, sequence), ...]`` in file order."""
    records: list[tuple[str, str]] = []
    acc, chunks = None, []
    with Path(path).open() as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if acc is not None:
                    records.append((acc, "".join(chunks)))
                    if limit and len(records) >= limit:
                        return records
                acc, chunks = _accession(line), []
            elif line:
                chunks.append(line)
    if acc is not None and not (limit and len(records) >= limit):
        records.append((acc, "".join(chunks)))
    return records
