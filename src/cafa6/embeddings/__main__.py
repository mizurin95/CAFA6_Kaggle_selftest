"""Extract embeddings for a random FASTA subset and benchmark throughput.

    python -m cafa6.embeddings --fasta Data/Train/train_sequences.fasta --n 2000 \
        --out /workspace/artifacts/embeddings/train_subset --extrapolate-fasta Data/Test/testsuperset.fasta
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from cafa6.embeddings import EmbeddingExtractor, read_fasta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fasta", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="facebook/esm2_t33_650M_UR50D")
    p.add_argument("--policy", default="sliding_window")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--cache", default="/workspace/artifacts/embeddings/cache")
    p.add_argument("--out", required=True)
    p.add_argument("--extrapolate-fasta", help="FASTA whose size/length mix to extrapolate to")
    a = p.parse_args()

    records = read_fasta(a.fasta)
    random.Random(a.seed).shuffle(records)
    records = records[: a.n]
    ex = EmbeddingExtractor(a.model, cache_dir=a.cache, long_policy=a.policy,
                            max_tokens_per_batch=a.max_tokens)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    emb = ex.embed([s for _, s in records])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    residues = sum(len(s) for _, s in records)
    bench = {
        "model": a.model, "policy": a.policy, "device": ex.device, "dtype": ex.dtype,
        "n_sequences": len(records), "seconds": dt, "computed": ex.stats.computed,
        "cache_hits": ex.stats.cache_hits, "windows": ex.stats.windows,
        "oom_retries": ex.stats.oom_retries, "max_tokens_per_batch_final": ex.max_tokens_per_batch,
        "sequences_per_second": ex.stats.computed / dt if ex.stats.computed else None,
        "residues_per_second": residues / dt if ex.stats.computed else None,
        "mean_length": residues / len(records),
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    if a.extrapolate_fasta and ex.stats.computed:
        tgt = read_fasta(a.extrapolate_fasta)
        res_t = sum(len(s) for _, s in tgt)
        bench["target_n_sequences"] = len(tgt)
        bench["estimate_hours_by_sequences"] = len(tgt) / bench["sequences_per_second"] / 3600
        bench["estimate_hours_by_residues"] = res_t / bench["residues_per_second"] / 3600
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb.astype(np.float16))
    (out / "ids.txt").write_text("\n".join(i for i, _ in records))
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
