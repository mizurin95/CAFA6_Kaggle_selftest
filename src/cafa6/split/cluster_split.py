from __future__ import annotations

import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

MAX_THREADS = 4  # shared machine: never use more
MEMORY_LIMIT = "4G"
SENSITIVITY = 7.0  # MMseqs2 -s for the similarity search (default 5.7 misses remote pairs)

LEAKAGE_NOTE = (
    "Cluster split does not remove leakage completely: it only separates pairs that "
    "MMseqs2 detects at or above the identity threshold. Remote homologs below the "
    "threshold (or missed by the search) can still cross folds, and it does not "
    "simulate the CAFA 6 temporal evaluation (new Annotation on proteins already in "
    "the Train set, i.e. PK)."
)


def _mmseqs(*args: str, threads: int) -> None:
    cmd = ["mmseqs", *args, "--threads", str(min(threads, MAX_THREADS)),
           "--split-memory-limit", MEMORY_LIMIT, "-v", "1"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _clean_fasta(fasta: Path, workdir: Path) -> tuple[Path, list[str]]:
    """Rewrite FASTA with ids 0..n-1 (MMseqs2 rewrites UniProt ids like sp|ACC|NAME).

    Returns (clean path, original ids by position).
    """
    workdir.mkdir(parents=True, exist_ok=True)
    clean, names = workdir / "clean.fasta", []
    with Path(fasta).open() as src, clean.open("w") as dst:
        for line in src:
            if line.startswith(">"):
                names.append(line[1:].split()[0])
                dst.write(f">{len(names) - 1}\n")
            else:
                dst.write(line)
    return clean, names


def _search(fasta: Path, workdir: Path, floor: float, coverage: float,
            sensitivity: float, threads: int):
    """Yield (query, target, identity) for all-vs-all hits with identity >= floor."""
    clean, names = _clean_fasta(fasta, workdir)
    out = workdir / "hits.m8"
    _mmseqs("easy-search", str(clean), str(clean), str(out), str(workdir / "tmp"),
            "--min-seq-id", str(floor), "-c", str(coverage), "--cov-mode", "0",
            "-s", str(sensitivity), "--format-output", "query,target,fident",
            threads=threads)
    with out.open() as fh:  # streamed: the hit list can be large
        for line in fh:
            q, t, ident = line.rstrip("\n").split("\t")
            if q != t:
                yield names[int(q)], names[int(t)], float(ident)


def _read_ids(fasta: Path) -> list[str]:
    with Path(fasta).open() as fh:
        return [l[1:].split()[0] for l in fh if l.startswith(">")]


def cluster_fasta(fasta, workdir, min_seq_id: float = 0.5, coverage: float = 0.8,
                  threads: int = MAX_THREADS) -> dict[str, str]:
    """MMseqs2 cluster; returns {protein: cluster id (representative)}."""
    clean, names = _clean_fasta(Path(fasta), Path(workdir))
    workdir = Path(workdir)
    prefix = workdir / "clu"
    _mmseqs("easy-cluster", str(clean), str(prefix), str(workdir / "tmp"),
            "--min-seq-id", str(min_seq_id), "-c", str(coverage), "--cov-mode", "0",
            threads=threads)
    clusters: dict[str, str] = {}
    with Path(f"{prefix}_cluster.tsv").open() as fh:
        for line in fh:
            rep, member = line.rstrip("\n").split("\t")
            clusters[names[int(member)]] = names[int(rep)]
    return clusters


def _merge_linked(clusters: dict[str, str], links) -> dict[str, str]:
    """Union clusters joined by any (a, b) link; id = smallest representative."""
    parent = {c: c for c in set(clusters.values())}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(clusters[a]), find(clusters[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {p: find(c) for p, c in clusters.items()}


def assign_folds(clusters: dict[str, str], n_folds: int = 5, seed: int = 0) -> dict[str, int]:
    """Greedy balanced assignment of whole clusters to folds (largest first)."""
    members: dict[str, list[str]] = defaultdict(list)
    for p, c in clusters.items():
        members[c].append(p)
    order = sorted(members)  # canonical order, independent of input order
    random.Random(seed).shuffle(order)
    order.sort(key=lambda c: -len(members[c]))  # stable: seed breaks size ties
    sizes = [0] * n_folds
    folds: dict[str, int] = {}
    for c in order:
        k = min(range(n_folds), key=lambda i: (sizes[i], i))
        sizes[k] += len(members[c])
        for p in members[c]:
            folds[p] = k
    return folds


def max_cross_fold_identity(fasta, folds: dict[str, int], workdir, floor: float = 0.3,
                            coverage: float = 0.8, threads: int = MAX_THREADS):
    """Highest identity found (>= floor) between proteins in different folds.

    Returns (identity, (a, b)); (0.0, None) when no cross-fold hit reaches floor.
    Uses a more sensitive search (-s 7.0) than the clustering.
    """
    hits = _search(Path(fasta), Path(workdir), floor, coverage, SENSITIVITY, threads)
    return _max_cross(hits, folds)


def _max_cross(hits, folds: dict[str, int]):
    best, pair = 0.0, None
    for q, t, ident in hits:
        if q in folds and t in folds and folds[q] != folds[t] and ident > best:
            best, pair = ident, (q, t)
    return best, pair


def build_cluster_split(fasta, out_dir, n_folds: int = 5, seed: int = 0,
                        min_seq_id: float = 0.5, coverage: float = 0.8,
                        threads: int = MAX_THREADS) -> dict:
    """Cluster, merge clusters linked above threshold, assign folds, verify, report.

    Writes ``folds.tsv`` (protein, fold) and ``report.json`` into ``out_dir``.
    """
    fasta, out_dir = Path(fasta), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters = cluster_fasta(fasta, out_dir / "cluster", min_seq_id, coverage, threads)
    # Greedy set-cover clustering can leave similar proteins in different clusters:
    # one sensitive all-vs-all search finds them, and clusters joined by a hit
    # >= threshold are merged so none can cross folds. The same hit list (down to
    # a lower floor) is then used to report the highest cross-fold identity, so
    # "passed" is relative to this search's sensitivity (see LEAKAGE_NOTE).
    hits = list(_search(fasta, out_dir / "search", max(min_seq_id - 0.2, 0.2),
                        coverage, SENSITIVITY, threads))
    clusters = _merge_linked(
        clusters, ((q, t) for q, t, i in hits if i >= min_seq_id and q in clusters and t in clusters))
    folds = assign_folds(clusters, n_folds, seed)
    max_id, pair = _max_cross(hits, folds)
    sizes = [sum(1 for f in folds.values() if f == k) for k in range(n_folds)]
    report = {
        "n_proteins": len(folds),
        "n_clusters": len(set(clusters.values())),
        "largest_cluster": max(map(len, _group(clusters).values())),
        "n_folds": n_folds,
        "seed": seed,
        "threshold": min_seq_id,
        "coverage": coverage,
        "fold_sizes": sizes,
        "fold_size_ratio_max_min": (max(sizes) / min(sizes)) if min(sizes) else None,
        "max_cross_fold_identity": max_id,
        "max_cross_fold_pair": list(pair) if pair else None,
        "passed": max_id < min_seq_id,
        "note": LEAKAGE_NOTE,
    }
    with (out_dir / "folds.tsv").open("w") as fh:
        fh.write("protein\tfold\n")
        for p in _read_ids(fasta):
            fh.write(f"{p}\t{folds[p]}\n")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _group(clusters):
    g = defaultdict(list)
    for p, c in clusters.items():
        g[c].append(p)
    return g
