"""Ticket 14 building blocks.

Self-hit policy.  Every one of the 82,404 Train proteins is also in the Test superset (identical
sequence), so a plain search against the Train database finds each of them at 100% identity and would
copy its own Label set.  Validation (tickets 08, 13) never had that: the database held only other folds,
so a query could not find itself; and the MLPs are scored on proteins they were not trained on.  To keep
the final run consistent with what was validated, hits with query == subject are dropped.  Other
Train proteins stay in the database, including exact duplicates under a different accession (legitimate
homology).  DIAMOND is run with `-k keep+1` so that after dropping the self hit `keep` hits remain.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


def drop_self_hits(hits: pd.DataFrame, keep: int = 50) -> pd.DataFrame:
    """Remove rows with query == subject, then keep the `keep` best (bitscore) hits per query."""
    h = hits[hits["query"] != hits["subject"]]
    if not len(h):
        return h.reset_index(drop=True)
    h = h.sort_values(["query", "bitscore", "subject"], ascending=[True, False, True], kind="stable")
    h = h[h.groupby("query", sort=False).cumcount() < keep]
    return h.reset_index(drop=True)


def run_homology(sequences: dict, train_ids: Sequence[str], queries: Sequence[str], workdir, out_path,
                 threads: int = 4, keep: int = 50, shard: int = 40000, sensitivity: str = "--sensitive",
                 evalue: float = 1e-3) -> dict:
    """DIAMOND of `queries` against a database of `train_ids`; self hits dropped; hits to `out_path`."""
    from cafa6.homology.diamond import DiamondSearcher

    t0 = time.time()
    s = DiamondSearcher(sequences, list(train_ids), workdir, threads=threads, sensitivity=sensitivity,
                        evalue=evalue, max_targets=keep + 1)
    parts, raw_rows, self_rows = [], 0, 0
    queries = list(queries)
    for lo in range(0, len(queries), shard):
        h = s.search(queries[lo:lo + shard])
        raw_rows += len(h)
        self_rows += int((h["query"] == h["subject"]).sum())
        parts.append(drop_self_hits(h, keep))
        print(json.dumps({"event": "homology", "done": min(lo + shard, len(queries)), "total": len(queries),
                          "elapsed_s": round(time.time() - t0, 1)}), flush=True)
    hits = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    hits.to_csv(out_path, sep="\t", index=False)
    return {"queries": len(queries), "database_proteins": len(train_ids), "raw_rows": raw_rows,
            "self_hit_rows": self_rows, "kept_rows": int(len(hits)),
            "queries_with_hit": int(hits["query"].nunique()) if len(hits) else 0, **s.stats,
            "wall_seconds": time.time() - t0}


def embedding_lookup(emb_dir):
    """embed(ids) -> float32 matrix, from a finished extraction directory (embeddings.npy + ids.txt)."""
    emb_dir = Path(emb_dir)
    ids = (emb_dir / "ids.txt").read_text().split("\n")
    index = {p: i for i, p in enumerate(ids)}
    x = np.load(emb_dir / "embeddings.npy", mmap_mode="r")
    assert len(ids) == len(x), "ids.txt and embeddings.npy disagree"

    def embed(proteins):
        return np.asarray(x[[index[p] for p in proteins]], dtype=np.float32)

    return embed


def build_ensemble_predictor(data_dir, config: dict):
    """Factory for `python -m cafa6.submission --predictor cafa6.testsuperset:build_ensemble_predictor`.

    config keys: hits (tsv from run_homology), weights (json), models {name: path.pt}, embeddings
    {name: dir}, aggregation (default bitscore_vote), device (default cuda).
    """
    from cafa6.data import GoGraph, build_label_sets, load_annotations
    from cafa6.ensemble.blend import AspectWeights
    from cafa6.ensemble.predictor import EnsemblePredictor, MlpPredictor
    from cafa6.homology import HomologyPredictor

    data_dir = Path(data_dir)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    labels = build_label_sets(load_annotations(data_dir / "Train" / "train_terms.tsv"), graph)
    hits = pd.read_csv(config["hits"], sep="\t")
    homology = HomologyPredictor({}, labels, hits=hits, aggregation=config.get("aggregation", "bitscore_vote"))
    device = config.get("device", "cuda")
    mlps = {n: MlpPredictor.load(p, embedding_lookup(config["embeddings"][n]), device=device)
            for n, p in config["models"].items()}
    weights = {aspect: AspectWeights.from_dict(w) for aspect, w in json.loads(Path(config["weights"]).read_text()).items()}
    return EnsemblePredictor(graph, homology, mlps, weights)


def main(argv=None) -> int:
    import argparse
    import resource

    from cafa6.data import read_fasta_dict

    ap = argparse.ArgumentParser(description="DIAMOND of the Test superset against the full Train set (self hits dropped).")
    ap.add_argument("--data-dir", type=Path, default=Path("Data"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/test_superset/hits.tsv.gz"))
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/diamond_test"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stats", type=Path, default=Path("artifacts/test_superset/homology_stats.json"))
    args = ap.parse_args(argv)
    train_seqs = read_fasta_dict(args.data_dir / "Train" / "train_sequences.fasta")
    test_seqs = read_fasta_dict(args.data_dir / "Test" / "testsuperset.fasta")
    differ = sum(1 for k in train_seqs if k in test_seqs and train_seqs[k] != test_seqs[k])
    assert not differ, f"{differ} accessions have different sequences in Train and Test"
    seqs = {**train_seqs, **test_seqs}
    st = run_homology(seqs, sorted(train_seqs), sorted(test_seqs), args.workdir, args.out, args.threads)
    st["overlap_train_test"] = len(set(train_seqs) & set(test_seqs))
    st["peak_python_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    args.stats.write_text(json.dumps(st, indent=1))
    print(json.dumps(st, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
