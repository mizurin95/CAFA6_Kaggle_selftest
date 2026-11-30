"""ProtT5 Embedding extractor (encoder only).

Same mechanisms as the ESM2 extractor in ``cafa6.embeddings`` (token-budget batching, adaptive
batch size on out-of-memory with ``EmbeddingMemoryError`` if one window cannot fit, sha1-keyed
disk cache, deterministic output); this class reuses that code by subclassing it and only
replaces model loading, input formatting and the pooling offsets.

Input format (ProtT5): residues separated by single spaces, the rare amino acids U Z O B mapped
to X.  The tokenizer appends one ``</s>`` token (no BOS), so residue r sits at token r.  Output:
mean over residues of the last encoder layer, excluding ``</s>`` and padding.

Long-sequence policy: same two named policies as ESM2 (``sliding_window`` default, ``truncate``)
via ``max_length`` (default 1022 residues, the same window as ESM2 so the two embeddings cover
the same sequence parts and cost grows at most linearly beyond it; T5 uses relative position
bias, so there is no hard model limit, but attention memory grows quadratically with length).
"""
from __future__ import annotations

import re

import numpy as np
import torch

from cafa6.embeddings.cache import DiskCache
from cafa6.embeddings.extractor import (
    LONG_POLICIES,
    EmbeddingExtractor,
    ExtractionStats,
    _import_transformers,
    _slug,
)

DEFAULT_MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
_RARE = re.compile(r"[UZOB]")


def format_sequence(sequence: str) -> str:
    """ProtT5 input text: ``"MKT"`` -> ``"M K T"``; U, Z, O, B -> X."""
    return " ".join(_RARE.sub("X", sequence.upper()))


class SentencePieceTokenizer:
    """Minimal T5 tokenizer over the checkpoint's ``spiece.model`` (28 pieces: 20 amino acids,
    X, specials).  Equivalent to ``T5Tokenizer`` for ProtT5 (one ``\u2581X`` piece per residue,
    ``</s>`` appended, pad id 0); used because ``AutoTokenizer``/``T5Tokenizer`` in the image's
    transformers 5.x try to read the file as a tiktoken vocabulary and fail."""

    EOS, PAD = 1, 0

    def __init__(self, model_file: str):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=model_file)

    def __call__(self, texts, return_tensors="pt", padding=True):
        ids = [self.sp.encode(t) + [self.EOS] for t in texts]
        n = max(map(len, ids))
        x = torch.full((len(ids), n), self.PAD, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for i, r in enumerate(ids):
            x[i, : len(r)] = torch.tensor(r)
            m[i, : len(r)] = 1
        return {"input_ids": x, "attention_mask": m}


class ProtT5Extractor(EmbeddingExtractor):
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir="/workspace/artifacts/embeddings",
        device: str | None = None,
        dtype: str = "auto",
        max_length: int = 1022,
        long_policy: str = "sliding_window",
        window_overlap: int = 256,
        max_tokens_per_batch: int = 8192,
        flush_every: int = 2048,
        oom_exceptions: tuple[type[BaseException], ...] = (),
        model_cache_dir: str | None = None,
        model=None,
        tokenizer=None,
    ):
        # ``model`` / ``tokenizer`` can be injected (tests use a tiny random encoder).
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

        if model is None or tokenizer is None:
            _import_transformers()
            from huggingface_hub import hf_hub_download
            from transformers import T5EncoderModel

            # Weights go to HF_HOME (/cache/huggingface, the cafa6-cache Docker volume).
            tokenizer = SentencePieceTokenizer(
                hf_hub_download(model_name, "spiece.model", cache_dir=model_cache_dir))
            model = T5EncoderModel.from_pretrained(model_name, dtype=getattr(torch, dtype),
                                                   cache_dir=model_cache_dir)
        self.tokenizer = tokenizer
        self.model = model.to(self.device).eval()
        self.dim = self.model.config.d_model

    @torch.no_grad()
    def _forward(self, items):
        enc = self.tokenizer([format_sequence(t) for _, t, _, _ in items], return_tensors="pt",
                             padding=True)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hidden = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        hidden = hidden.last_hidden_state.float()
        res = []
        for row, (idx, _, lo, hi) in enumerate(items):
            # no BOS: residue r sits at token r; the final </s> is never inside [lo, hi)
            res.append((idx, hidden[row, lo:hi].sum(0).cpu().numpy(), hi - lo))
        if self.device.startswith("cuda"):
            self.stats.peak_vram_bytes = max(self.stats.peak_vram_bytes, torch.cuda.max_memory_allocated())
        return res
