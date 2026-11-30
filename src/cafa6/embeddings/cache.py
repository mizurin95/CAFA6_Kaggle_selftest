"""Append-only on-disk embedding cache keyed by sequence content.

Layout: ``<dir>/shard-<uuid>.emb.npy`` (rows x dim) and ``shard-<uuid>.keys.npy``
(sha1 of each sequence). The keys file is written last, so a shard without it is
an incomplete write and is ignored.
"""
import hashlib
import os
import uuid
from pathlib import Path

import numpy as np


def sequence_key(sequence: str) -> str:
    return hashlib.sha1(sequence.encode()).hexdigest()


class DiskCache:
    MAX_OPEN = 128

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, tuple[Path, int]] = {}
        for keys_path in sorted(self.dir.glob("shard-*.keys.npy")):
            emb_path = keys_path.with_name(keys_path.name.replace(".keys.", ".emb."))
            if not emb_path.exists():
                continue
            for row, key in enumerate(np.load(keys_path)):
                self._index.setdefault(str(key), (emb_path, row))
        self._open: dict[Path, np.ndarray] = {}  # at most MAX_OPEN memory maps (insertion order = age)

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def get(self, key: str) -> np.ndarray:
        path, row = self._index[key]
        if path not in self._open:
            while len(self._open) >= self.MAX_OPEN:  # one fd per mmap: thousands of shards exhaust ulimit -n
                self._open.pop(next(iter(self._open)))
            self._open[path] = np.load(path, mmap_mode="r")
        return np.array(self._open[path][row])

    def put_many(self, keys: list[str], embeddings: np.ndarray) -> None:
        if not keys:
            return
        name = f"shard-{uuid.uuid4().hex}"
        emb_path = self.dir / f"{name}.emb.npy"
        keys_path = self.dir / f"{name}.keys.npy"
        tmp = self.dir / f"{name}.tmp.npy"
        np.save(tmp, embeddings)
        os.replace(tmp, emb_path)
        tmp_k = self.dir / f"{name}.keys.tmp.npy"
        np.save(tmp_k, np.array(keys))
        os.replace(tmp_k, keys_path)  # commit marker
        for row, key in enumerate(keys):
            self._index.setdefault(key, (emb_path, row))
