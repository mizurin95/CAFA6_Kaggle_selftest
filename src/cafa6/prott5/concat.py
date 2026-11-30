"""Concatenate two embedding directories (same ids) into one, for the MLP comparison.

    python -m cafa6.prott5.concat --a artifacts/embeddings/train_esm2 --b artifacts/embeddings/train_prott5 \
        --out artifacts/embeddings/train_esm2_prott5

Each input holds ``embeddings.npy`` (n x d, float16) and ``ids.txt``.  No per-block scaling is
done here (the MLP runner already standardises every input column by the train-fold mean/std);
the blocks are simply joined: output dim = d_a + d_b.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def concat(dir_a, dir_b, out) -> tuple[int, int]:
    a_dir, b_dir, out = Path(dir_a), Path(dir_b), Path(out)
    ids_a = (a_dir / "ids.txt").read_text().split("\n")
    ids_b = (b_dir / "ids.txt").read_text().split("\n")
    if ids_a != ids_b:
        raise ValueError("the two embedding directories must list the same ids in the same order")
    a = np.load(a_dir / "embeddings.npy", mmap_mode="r")
    b = np.load(b_dir / "embeddings.npy", mmap_mode="r")
    out.mkdir(parents=True, exist_ok=True)
    mat = np.lib.format.open_memmap(out / "embeddings.tmp.npy", mode="w+", dtype=np.float16,
                                    shape=(len(ids_a), a.shape[1] + b.shape[1]))
    for lo in range(0, len(ids_a), 8192):
        mat[lo : lo + 8192] = np.concatenate([a[lo : lo + 8192], b[lo : lo + 8192]], axis=1)
    mat.flush()
    del mat
    (out / "ids.txt").write_text("\n".join(ids_a))
    (out / "embeddings.tmp.npy").replace(out / "embeddings.npy")
    return len(ids_a), a.shape[1] + b.shape[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    print(concat(args.a, args.b, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
