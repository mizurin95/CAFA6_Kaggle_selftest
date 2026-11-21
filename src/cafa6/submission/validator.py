"""Validator for a submission file: every competition rule that can be checked on the file itself."""
from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Collection, Iterator

import numpy as np
import pandas as pd

from cafa6.data import GoGraph

MAX_TERMS_PER_PROTEIN = 1500
_CONF_RE = re.compile(r"(0?\.\d+|[01](\.0*)?)")  # plain decimal; no sign, exponent, NaN or Inf
_GO_RE = re.compile(r"GO:\d{7}")
_COLS = ["protein", "term", "confidence", "extra"]


def _confidence_ok(text: str) -> bool:
    """True for a plain decimal in (0, 1] with at most 3 significant figures."""
    if not _CONF_RE.fullmatch(text):
        return False
    value = Decimal(text)
    return 0 < value <= 1 and len(value.normalize().as_tuple().digits) <= 3


def _read_chunks(path: Path, chunk_rows: int) -> Iterator[pd.DataFrame]:
    """Chunks with columns protein, term, confidence, extra (all str) and a `line` column (1-based)."""
    reader = pd.read_csv(
        path, sep="\t", header=None, names=_COLS, dtype=str, keep_default_na=False,
        quoting=3, skip_blank_lines=False, chunksize=chunk_rows, encoding="utf-8",
        encoding_errors="replace",
    )
    start = 1
    for chunk in reader:
        chunk = chunk.copy()
        chunk["line"] = np.arange(start, start + len(chunk))
        start += len(chunk)
        yield chunk


class _Errors:
    def __init__(self, limit: int = 20):
        self.limit = limit
        self.items: list[str] = []

    def add(self, what: str, mask: pd.Series | None, chunk: pd.DataFrame | None = None, count: int | None = None):
        n = int(mask.sum()) if mask is not None else (count or 1)
        if n == 0:
            return
        where = f" (first at line {int(chunk.loc[mask, 'line'].iloc[0])})" if chunk is not None and mask is not None else ""
        if len(self.items) < self.limit:
            self.items.append(f"{n} row(s): {what}{where}")


def _format_pass(path, graph, test_ids, chunk_rows, errors: _Errors):
    for chunk in _read_chunks(path, chunk_rows):
        go = chunk[chunk["term"] != "Text"]  # optional Text rows (ID, Text, confidence, text) are not checked
        errors.add("non-GO row has a 4th field", go["extra"] != "", go)
        errors.add("protein not in the Test superset", ~go["protein"].isin(test_ids), go)
        errors.add("GO term not valid in the GO graph", ~go["term"].isin(graph.terms), go)
        uniq = go["confidence"].unique()
        bad = {c for c in uniq if not _confidence_ok(c)}
        errors.add("confidence is not a plain decimal in (0, 1] with <= 3 significant figures "
                   "(or the file has a header)", go["confidence"].isin(bad), go)
        text = chunk[chunk["term"] == "Text"]
        errors.add("Text row with empty or invalid confidence", ~text["confidence"].isin({c for c in text["confidence"].unique() if _confidence_ok(c)}), text)


def _structure_contiguous(path, chunk_rows, max_terms, errors: _Errors) -> bool:
    """Duplicates and per-protein counts assuming each protein's rows are adjacent.

    Streams with bounded memory. Returns False as soon as a protein reappears after its block ended.
    """
    closed: set[str] = set()
    carry = None
    dup = over = 0

    def process(rows: pd.DataFrame) -> bool:
        nonlocal dup, over
        if rows.empty:
            return True
        runs = (rows["protein"] != rows["protein"].shift()).sum()
        names = rows["protein"].unique()
        if runs != len(names) or any(n in closed for n in names):
            return False
        closed.update(names)
        dup += int(rows.duplicated(["protein", "term"]).sum())
        over += int((rows.groupby("protein", sort=False).size() > max_terms).sum())
        return True

    for chunk in _read_chunks(path, chunk_rows):
        go = chunk.loc[chunk["term"] != "Text", ["protein", "term"]]
        if carry is not None:
            go = pd.concat([carry, go], ignore_index=True)
        if go.empty:
            carry = None
            continue
        last = go["protein"].iloc[-1]
        tail = (go["protein"] != last)[::-1].cummax()[::-1]  # rows before the final run
        done, carry = go[tail.to_numpy()], go[~tail.to_numpy()]
        if not process(done):
            return False
    if carry is not None and not process(carry):
        return False
    if dup:
        errors.add("duplicate (protein, GO term) pair", None, count=dup)
    if over:
        errors.add(f"protein(s) with more than {max_terms} terms", None, count=over)
    return True


def _structure_global(path, graph, test_ids, chunk_rows, max_terms, errors: _Errors):
    """Same checks without the adjacency assumption; keeps one int64 key per row in memory."""
    p_code = {p: i for i, p in enumerate(sorted(test_ids))}
    t_code = {t: i for i, t in enumerate(sorted(graph.terms))}
    keys = []
    for chunk in _read_chunks(path, chunk_rows):
        go = chunk[chunk["term"] != "Text"]
        p, t = go["protein"].map(p_code), go["term"].map(t_code)
        ok = p.notna() & t.notna()
        keys.append((p[ok].to_numpy(np.int64) * len(t_code) + t[ok].to_numpy(np.int64)))
    key = np.sort(np.concatenate(keys)) if keys else np.empty(0, np.int64)
    same = key[1:] == key[:-1]
    if same.any():
        errors.add("duplicate (protein, GO term) pair", None, count=int(same.sum()))
    counts = np.bincount(key // len(t_code), minlength=len(p_code)) if len(key) else np.zeros(1)
    if (counts > max_terms).any():
        errors.add(f"protein(s) with more than {max_terms} terms", None, count=int((counts > max_terms).sum()))


def validate_submission(
    path: str | Path,
    graph: GoGraph,
    test_protein_ids: Collection[str],
    max_terms: int = MAX_TERMS_PER_PROTEIN,
    chunk_rows: int = 1_000_000,
) -> list[str]:
    """Check an existing submission file; returns a list of problems (empty means valid).

    Checks: no header, tab-separated, Confidence a plain decimal in (0, 1] with at most 3
    significant figures (so no 0, NaN, Inf or exponent), no duplicate (protein, GO term) pair,
    proteins in `test_protein_ids`, GO terms valid in `graph`, at most `max_terms` GO terms per
    protein. Optional Text rows (`ID<TAB>Text<TAB>confidence<TAB>text`) are tolerated and not
    checked beyond their confidence. Reads the file in chunks, so memory stays bounded when each
    protein's lines are adjacent (as the writer produces); otherwise it keeps 8 bytes per row.
    """
    path = Path(path)
    test_ids = set(test_protein_ids)
    errors = _Errors()
    try:
        _format_pass(path, graph, test_ids, chunk_rows, errors)
        if not _structure_contiguous(path, chunk_rows, max_terms, errors):
            _structure_global(path, graph, test_ids, chunk_rows, max_terms, errors)
    except pd.errors.ParserError as exc:
        errors.add(f"malformed line: {exc}", None)
    return errors.items
