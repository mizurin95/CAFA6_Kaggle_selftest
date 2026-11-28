"""Extract ESM2 embeddings for every Train set protein into one ordered float16 matrix.

Resumable: the extractor's disk cache stores finished sequences, so a restart only computes the rest.
    python -m cafa6.training.extract --fasta Data/Train/train_sequences.fasta --out artifacts/embeddings/train_esm2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cafa6.embeddings import EmbeddingExtractor, read_fasta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/workspace/artifacts/embeddings/cache")
    ap.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=16384)
    args = ap.parse_args(argv)
    import torch

    records = read_fasta(args.fasta)
    ex = EmbeddingExtractor(args.model, cache_dir=args.cache, long_policy="sliding_window",
                            max_tokens_per_batch=args.max_tokens)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mat = np.lib.format.open_memmap(out / "embeddings.tmp.npy", mode="w+", dtype=np.float16,
                                    shape=(len(records), ex.dim))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for lo in range(0, len(records), args.chunk):
        part = records[lo:lo + args.chunk]
        mat[lo:lo + len(part)] = ex.embed([s for _, s in part]).astype(np.float16)
        el = time.time() - t0
        print(json.dumps({"done": lo + len(part), "total": len(records), "elapsed_s": round(el),
                          "computed": ex.stats.computed, "cache_hits": ex.stats.cache_hits,
                          "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)
    mat.flush()
    del mat
    (out / "ids.txt").write_text("\n".join(i for i, _ in records))
    (out / "embeddings.tmp.npy").replace(out / "embeddings.npy")
    print("finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
