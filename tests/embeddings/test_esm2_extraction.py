"""Seam: cafa6.embeddings public interface (ESM2 Embedding extractor).

Uses the tiny public checkpoint esm2_t6_8M on CPU in fp32 so tests are fast and
independent of the 650M production model.
"""
import numpy as np
import pytest

from cafa6.embeddings import (
    EmbeddingExtractor,
    EmbeddingMemoryError,
    plan_batches,
    read_fasta,
)

TINY = "facebook/esm2_t6_8M_UR50D"
SEQS = [
    "MRWQEMGYIFYPRKLR",
    "MAGIIKKQILKHLSRFTKNLSPDKINLSTLKGEGELKNLELDEEVLQNMLDLPTW",
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ",
    "GSHM",
]


def make(tmp_path, **kw):
    kw.setdefault("device", "cpu")
    kw.setdefault("dtype", "float32")
    return EmbeddingExtractor(TINY, cache_dir=tmp_path / "cache", **kw)


def test_one_embedding_per_sequence_in_input_order(tmp_path):
    ex = make(tmp_path)
    emb = ex.embed(SEQS)
    assert emb.shape == (4, 320)  # esm2_t6_8M hidden size
    assert np.isfinite(emb).all()
    single = make(tmp_path / "other").embed([SEQS[2]])
    np.testing.assert_allclose(emb[2], single[0], atol=1e-4)


def test_embedding_is_deterministic_for_same_model_and_input(tmp_path):
    a = make(tmp_path / "a").embed(SEQS)
    b = make(tmp_path / "b").embed(SEQS)
    np.testing.assert_array_equal(a, b)


def test_result_does_not_depend_on_batching(tmp_path):
    small = make(tmp_path / "a", max_tokens_per_batch=64).embed(SEQS)
    big = make(tmp_path / "b", max_tokens_per_batch=100_000).embed(SEQS)
    np.testing.assert_allclose(small, big, atol=1e-4)


def test_plan_batches_respects_token_budget_and_covers_every_item():
    lengths = [10, 500, 30, 30, 1000, 5]
    batches = plan_batches(lengths, max_tokens=1100)
    assert sorted(i for b in batches for i in b) == list(range(6))
    for b in batches:
        assert len(b) * max(lengths[i] for i in b) <= 1100 or len(b) == 1


def test_second_run_reuses_disk_cache_without_recomputing(tmp_path):
    ex = make(tmp_path)
    first = ex.embed(SEQS)
    assert ex.stats.computed == 4

    again = make(tmp_path)  # fresh process-like instance, same cache dir

    def boom(*a, **k):
        raise AssertionError("model must not run on a full cache hit")

    again.model.forward = boom
    second = again.embed(SEQS)
    assert again.stats.computed == 0 and again.stats.cache_hits == 4
    np.testing.assert_array_equal(first, second)


def test_cache_computes_only_missing_sequences(tmp_path):
    ex = make(tmp_path)
    ex.embed(SEQS[:2])
    ex2 = make(tmp_path)
    ex2.embed(SEQS)
    assert (ex2.stats.computed, ex2.stats.cache_hits) == (2, 2)


def test_cache_is_keyed_by_model_and_policy(tmp_path):
    make(tmp_path, long_policy="truncate").embed(SEQS[:1])
    other = make(tmp_path, long_policy="sliding_window")
    other.embed(SEQS[:1])
    assert other.stats.cache_hits == 0


def test_long_sequence_policies_are_named_and_differ(tmp_path):
    rng = np.random.default_rng(0)
    long_seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 150))
    trunc = make(tmp_path / "t", long_policy="truncate", max_length=60).embed([long_seq])
    slide = make(tmp_path / "s", long_policy="sliding_window", max_length=60,
                 window_overlap=20).embed([long_seq])
    assert trunc.shape == slide.shape == (1, 320)
    assert not np.allclose(trunc, slide, atol=1e-3)  # tail residues change the sliding result
    # truncation ignores everything past max_length
    head_only = make(tmp_path / "h", long_policy="truncate", max_length=60).embed([long_seq[:60]])
    np.testing.assert_allclose(trunc, head_only, atol=1e-5)


def test_sliding_window_equals_full_pass_when_sequence_fits(tmp_path):
    seq = SEQS[1]
    a = make(tmp_path / "a", long_policy="sliding_window", max_length=1022).embed([seq])
    b = make(tmp_path / "b", long_policy="truncate", max_length=1022).embed([seq])
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_unknown_policy_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="long_policy"):
        make(tmp_path, long_policy="whatever")


def test_batch_size_adapts_after_out_of_memory(tmp_path):
    ex = make(tmp_path / "a", max_tokens_per_batch=100_000, oom_exceptions=(MemoryError_,))
    ref = make(tmp_path / "ref").embed(SEQS)
    real = ex.model.forward

    def flaky(*args, **kw):
        if kw["input_ids"].shape[0] > 2:
            raise MemoryError_()
        return real(*args, **kw)

    ex.model.forward = flaky
    
    np.testing.assert_allclose(ex.embed(SEQS), ref, atol=1e-4)
    assert ex.stats.oom_retries >= 1


def test_clear_error_when_even_one_sequence_does_not_fit(tmp_path):
    ex = make(tmp_path, oom_exceptions=(MemoryError_,))

    def always(*a, **k):
        raise MemoryError_()

    ex.model.forward = always
    
    with pytest.raises(EmbeddingMemoryError, match="single"):
        ex.embed(SEQS[:1])


class MemoryError_(RuntimeError):
    pass


def test_read_fasta_returns_id_and_sequence(tmp_path):
    p = tmp_path / "x.fasta"
    p.write_text(">sp|A0A0C5B5G6|MOTSC_HUMAN desc\nMRWQ\nEMGY\n>sp|B|X\nGSHM\n")
    assert read_fasta(p) == [("A0A0C5B5G6", "MRWQEMGY"), ("B", "GSHM")]
