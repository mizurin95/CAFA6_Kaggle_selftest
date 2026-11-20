"""ESM2 Embedding extractor: batched, disk-cached, memory-controlled."""
from cafa6.embeddings.extractor import (
    LONG_POLICIES,
    EmbeddingExtractor,
    EmbeddingMemoryError,
    ExtractionStats,
    plan_batches,
)
from cafa6.embeddings.fasta import read_fasta

__all__ = [
    "LONG_POLICIES",
    "EmbeddingExtractor",
    "EmbeddingMemoryError",
    "ExtractionStats",
    "plan_batches",
    "read_fasta",
]
