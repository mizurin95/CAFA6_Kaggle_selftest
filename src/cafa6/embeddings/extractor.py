"""ESM2 Embedding extractor.

Output: one mean-pooled (over residues, excluding BOS/EOS/padding) last-layer
embedding per sequence.

Long-sequence policy (sequences longer than ``max_length`` residues, 1022 for ESM2,
which is 9.3% of the Train set and 6.0% of the Test superset):

* ``sliding_window`` (default): overlapping windows; each residue is taken from the
  window in which it is most central (the overlap is split in half between
  neighbours), so every residue contributes exactly once to the mean. Nothing is
  silently lost; costs about 1.1x more compute overall.
* ``truncate``: keep the first ``max_length`` residues only (cheapest, but drops the
  tail of ~1 in 11 Train proteins, and a mean over a truncated prefix describes a
  different protein region than the label refers to).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch

from cafa6.embeddings.cache import DiskCache, sequence_key

LONG_POLICIES = ("sliding_window", "truncate")


class EmbeddingMemoryError(RuntimeError):
    """Raised when a single sequence window does not fit in memory."""


@dataclass
class ExtractionStats:
    computed: int = 0
    cache_hits: int = 0
    oom_retries: int = 0
    windows: int = 0
    peak_vram_bytes: int = 0


def plan_batches(lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Group item indices (longest first) so ``n_items * longest <= max_tokens``.

    An item that alone exceeds the budget still gets its own batch.
    """
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    batches: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) + 1) * lengths[cur[0]] > max_tokens:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


class EmbeddingExtractor:
    def __init__(
        self,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        cache_dir="/workspace/artifacts/embeddings",
        device: str | None = None,
        dtype: str = "auto",
        max_length: int = 1022,
        long_policy: str = "sliding_window",
        window_overlap: int = 256,
        max_tokens_per_batch: int = 16384,
        flush_every: int = 2048,
        oom_exceptions: tuple[type[BaseException], ...] = (),
        model_cache_dir: str | None = None,
    ):
        if long_policy not in LONG_POLICIES:
            raise ValueError(f"long_policy must be one of {LONG_POLICIES}, got {long_policy!r}")
        if long_policy == "sliding_window" and (window_overlap % 2 or not 0 <= window_overlap < max_length):
            raise ValueError("window_overlap must be even and < max_length")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            dtype = "float16" if self.device.startswith("cuda") else "float32"
        self.dtype = dtype
        self.model_name, self.max_length = model_name, max_length
        self.long_policy, self.window_overlap = long_policy, window_overlap
        self.max_tokens_per_batch = max_tokens_per_batch
        self.flush_every = flush_every
        self._oom_types = (torch.cuda.OutOfMemoryError, MemoryError, *oom_exceptions)
        self.stats = ExtractionStats()

        tag = f"{_slug(model_name)}__{dtype}__{long_policy}-{max_length}-{window_overlap}"
        self.cache = DiskCache(f"{cache_dir}/{tag}")
        self._store_dtype = np.float16 if dtype == "float16" else np.float32

        _import_transformers()
        from transformers import AutoTokenizer, EsmModel

        # Weights are downloaded to HF_HOME (/cache/huggingface, the cafa6-cache volume).
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=model_cache_dir)
        self.model = EsmModel.from_pretrained(
            model_name,
            add_pooling_layer=False,
            dtype=getattr(torch, dtype),
            cache_dir=model_cache_dir,
        ).to(self.device).eval()
        self.dim = self.model.config.hidden_size

    # ------------------------------------------------------------------ public
    def embed(self, sequences: list[str]) -> np.ndarray:
        """Return float32 array (len(sequences), dim); computes only cache misses."""
        for s in sequences:
            if not s:
                raise ValueError("empty sequence")
        keys = [sequence_key(s) for s in sequences]
        missing: dict[str, str] = {}
        for k, s in zip(keys, sequences):
            if k in self.cache:
                self.stats.cache_hits += 1
            else:
                missing.setdefault(k, s)
        todo = sorted(missing.items(), key=lambda kv: -len(kv[1]))
        for lo in range(0, len(todo), self.flush_every):
            chunk = todo[lo : lo + self.flush_every]
            vecs = self._compute([s for _, s in chunk]).astype(self._store_dtype)
            self.cache.put_many([k for k, _ in chunk], vecs)
            self.stats.computed += len(chunk)
        out = np.empty((len(sequences), self.dim), dtype=np.float32)
        for i, k in enumerate(keys):
            out[i] = self.cache.get(k)
        return out

    # ---------------------------------------------------------------- internals
    def _windows(self, length: int) -> list[tuple[int, int, int, int]]:
        """(start, end, keep_start, keep_end) per window, residue coordinates."""
        if self.long_policy == "truncate" or length <= self.max_length:
            end = min(length, self.max_length)
            return [(0, end, 0, end)]
        stride, half = self.max_length - self.window_overlap, self.window_overlap // 2
        out, s = [], 0
        while True:
            e = min(s + self.max_length, length)
            last = e >= length
            out.append((s, e, s if s == 0 else s + half, e if last else e - half))
            if last:
                return out
            s += stride

    def _compute(self, seqs: list[str]) -> np.ndarray:
        items = []  # (seq_idx, text, keep_lo, keep_hi) with keep relative to window
        for i, s in enumerate(seqs):
            for a, b, ka, kb in self._windows(len(s)):
                items.append((i, s[a:b], ka - a, kb - a))
        self.stats.windows += len(items)
        sums = np.zeros((len(seqs), self.dim), dtype=np.float64)
        counts = np.zeros(len(seqs))
        for batch in plan_batches([len(t) + 2 for _, t, _, _ in items], self.max_tokens_per_batch):
            for idx, vec, n in self._run([items[j] for j in batch]):
                sums[idx] += vec
                counts[idx] += n
        return (sums / counts[:, None]).astype(np.float32)

    def _run(self, items):
        tokens = max(len(t) for _, t, _, _ in items) + 2
        try:
            return self._forward(items)
        except self._oom_types as exc:
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            if len(items) == 1:
                raise EmbeddingMemoryError(
                    f"A single window of {tokens} tokens does not fit in memory on "
                    f"{self.device} ({self.model_name}, {self.dtype}); use a smaller "
                    "model or a smaller max_length."
                ) from exc
            self.stats.oom_retries += 1
            half = (len(items) + 1) // 2
            self.max_tokens_per_batch = max(tokens, half * tokens)
            return self._run(items[:half]) + self._run(items[half:])

    @torch.no_grad()
    def _forward(self, items):
        enc = self.tokenizer([t for _, t, _, _ in items], return_tensors="pt", padding=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hidden = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        hidden = hidden.last_hidden_state.float()
        res = []
        for row, (idx, _, lo, hi) in enumerate(items):
            # token 0 is BOS, so residue r sits at token r + 1
            res.append((idx, hidden[row, lo + 1 : hi + 1].sum(0).cpu().numpy(), hi - lo))
        if self.device.startswith("cuda"):
            self.stats.peak_vram_bytes = max(
                self.stats.peak_vram_bytes, torch.cuda.max_memory_allocated()
            )
        return res


def _import_transformers() -> None:
    """The Docker image ships a torchvision/torchaudio build that does not match its
    torch, which breaks ``import transformers``. ESM2 needs neither, so if they are
    broken we mask them. No-op on a healthy environment."""
    import sys

    for name in ("torchvision", "torchaudio"):
        try:
            __import__(name)
        except Exception:
            for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
                del sys.modules[k]
            sys.modules[name] = None
