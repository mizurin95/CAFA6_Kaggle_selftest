"""Benchmark or fully extract ProtT5 embeddings, with a JSON-lines progress log.

    # benchmark on a random subset (no matrix kept), extrapolated to Train and Test superset
    python -m cafa6.prott5.extract --fasta Data/Train/train_sequences.fasta --n 3000 \
        --out /workspace/artifacts/embeddings/prott5_bench --extrapolate Data/Train/train_sequences.fasta Data/Test/testsuperset.fasta
    # every protein, in file order, resumable through the disk cache
    python -m cafa6.prott5.extract --fasta Data/Train/train_sequences.fasta --out /workspace/artifacts/embeddings/train_prott5

Sequences are processed longest first in chunks; each chunk appends one line to
``<out>/progress.jsonl`` (and stdout): done, total, rate, vram, ram, eta (estimated from residues
done, since the work per sequence grows with length).  ``--dash-root`` also mirrors the lines
into ``<dash-root>/<run>/train_log.jsonl`` as ``event: "extract"`` records.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import random
import resource
import time
from pathlib import Path

import numpy as np

from cafa6.embeddings import read_fasta
from cafa6.prott5.extractor import DEFAULT_MODEL, ProtT5Extractor


def _ram_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB -> GiB


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, help="benchmark: random subset of this size (seed --seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--policy", default="sliding_window")
    ap.add_argument("--max-length", type=int, default=1022)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--cache", default="/workspace/artifacts/embeddings/cache")
    ap.add_argument("--extrapolate", nargs="*", default=[], help="FASTA files to extrapolate the time to")
    ap.add_argument("--dash-root", default=None)
    args = ap.parse_args(argv)
    import torch

    records = read_fasta(args.fasta)
    if args.n:
        random.Random(args.seed).shuffle(records)
        records = records[: args.n]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = ProtT5Extractor(args.model, cache_dir=args.cache, long_policy=args.policy, max_length=args.max_length,
                         max_tokens_per_batch=args.max_tokens)
    with contextlib.ExitStack() as stack:
        mirror = None
        if args.dash_root:
            d = Path(args.dash_root) / f"extract-prott5-{out.name}"
            d.mkdir(parents=True, exist_ok=True)
            mirror = stack.enter_context(open(d / "train_log.jsonl", "a", encoding="utf-8"))
        prog = stack.enter_context(open(out / "progress.jsonl", "a", encoding="utf-8"))
        return _extract(args, ex, records, out, mirror, prog, torch)


def _extract(args, ex, records, out, mirror, prog, torch) -> int:

    def emit(rec):
        line = json.dumps(rec, sort_keys=True)
        for fh in (prog, mirror):
            if fh:
                fh.write(line + "\n")
                fh.flush()
        print(line, flush=True)

    order = sorted(range(len(records)), key=lambda i: -len(records[i][1]))
    total_res = sum(len(s) for _, s in records)
    mat = None
    if not args.n:
        mat = np.lib.format.open_memmap(out / "embeddings.tmp.npy", mode="w+", dtype=np.float16,
                                        shape=(len(records), ex.dim))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    done_res = 0
    for lo in range(0, len(order), args.chunk):
        idx = order[lo : lo + args.chunk]
        emb = ex.embed([records[i][1] for i in idx])
        if mat is not None:
            mat[idx] = emb.astype(np.float16)
        done_res += sum(len(records[i][1]) for i in idx)
        el = time.time() - t0
        done = lo + len(idx)
        emit({"event": "extract", "time": time.time(), "run": f"prott5-{out.name}", "aspect": None,
              "done": done, "total": len(records), "elapsed_s": round(el, 1),
              "seq_per_s": round(done / el, 2), "res_per_s": round(done_res / el, 1),
              "computed": ex.stats.computed, "cache_hits": ex.stats.cache_hits,
              "oom_retries": ex.stats.oom_retries, "max_tokens": ex.max_tokens_per_batch,
              "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
              "peak_ram_gib": round(_ram_gib(), 2),
              "eta_s": round(el / done_res * (total_res - done_res)) if done_res else None})
    dt = time.time() - t0
    if mat is not None:
        mat.flush()
        del mat
        (out / "ids.txt").write_text("\n".join(i for i, _ in records))
        (out / "embeddings.tmp.npy").replace(out / "embeddings.npy")
    residues = total_res
    bench = {
        "model": args.model, "policy": args.policy, "dtype": ex.dtype, "n_sequences": len(records),
        "seconds": dt, "computed": ex.stats.computed, "cache_hits": ex.stats.cache_hits,
        "windows": ex.stats.windows, "oom_retries": ex.stats.oom_retries,
        "max_tokens_final": ex.max_tokens_per_batch, "mean_length": residues / len(records),
        "residues_per_second": residues / dt if ex.stats.computed else None,
        "sequences_per_second": ex.stats.computed / dt if ex.stats.computed else None,
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_ram_gib": _ram_gib(),
    }
    if ex.stats.computed and args.extrapolate:
        for path in args.extrapolate:
            tgt = read_fasta(path)
            n_res = sum(len(s) for _, s in tgt)
            bench[f"estimate_hours_{Path(path).stem}"] = {
                "n": len(tgt), "by_sequences": len(tgt) / bench["sequences_per_second"] / 3600,
                "by_residues": n_res / bench["residues_per_second"] / 3600}
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))
    print(json.dumps(bench, indent=2), flush=True)
    print("finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
