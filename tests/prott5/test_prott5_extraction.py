"""Seam: cafa6.prott5 public interface. A tiny random T5 encoder plus a stub tokenizer keep
the tests fast and independent of the 1.2B-parameter ProtT5 weights (they need no network)."""
import numpy as np
import pytest
import torch
from transformers import T5Config, T5EncoderModel

from cafa6.embeddings import EmbeddingMemoryError
from cafa6.prott5 import ProtT5Extractor, format_sequence

SEQS = ["MRWQEMGYIFYPRKLR", "MAGIIKKQILKHLSRFTKNLSPDKINLSTLKGEGELKNLELDEEVLQNMLDLPTW",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "GSHM"]
VOCAB = {a: i + 2 for i, a in enumerate("ACDEFGHIKLMNPQRSTVWYX")}


class StubTokenizer:
    """Mimics T5Tokenizer for ProtT5: one token per space-separated residue, then </s> (id 1)."""

    def __call__(self, texts, return_tensors="pt", padding=True):
        ids = [[VOCAB[c] for c in t.split(" ")] + [1] for t in texts]
        n = max(map(len, ids))
        x = torch.zeros(len(ids), n, dtype=torch.long)
        m = torch.zeros(len(ids), n, dtype=torch.long)
        for i, r in enumerate(ids):
            x[i, : len(r)] = torch.tensor(r)
            m[i, : len(r)] = 1
        return {"input_ids": x, "attention_mask": m}


class MemoryError_(Exception):
    pass


def boom(*a, **k):
    raise MemoryError_()


def make(tmp_path, **kw):
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=2, num_heads=2)
    model = T5EncoderModel(cfg).eval()
    kw.setdefault("device", "cpu")
    kw.setdefault("dtype", "float32")
    return ProtT5Extractor("tiny-t5", cache_dir=tmp_path / "cache", model=model,
                           tokenizer=StubTokenizer(), **kw)


def test_format_sequence_spaces_residues_and_maps_rare_amino_acids_to_x():
    assert format_sequence("MKT") == "M K T"
    assert format_sequence("AUZOBC") == "A X X X X C"


def test_one_embedding_per_sequence_in_input_order_and_excludes_eos(tmp_path):
    ex = make(tmp_path)
    emb = ex.embed(SEQS)
    assert emb.shape == (4, 16) and np.isfinite(emb).all()
    # independent reference: mean of encoder states over residue tokens only (not </s>)
    enc = StubTokenizer()([format_sequence(SEQS[2])])
    with torch.no_grad():
        h = ex.model(**enc).last_hidden_state[0]
    np.testing.assert_allclose(emb[2], h[: len(SEQS[2])].mean(0).numpy(), atol=1e-5)


def test_deterministic_and_independent_of_batching(tmp_path):
    a = make(tmp_path / "a", max_tokens_per_batch=40).embed(SEQS)
    b = make(tmp_path / "b", max_tokens_per_batch=100_000).embed(SEQS)
    c = make(tmp_path / "c", max_tokens_per_batch=100_000).embed(SEQS)
    np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_array_equal(b, c)


def test_rare_amino_acids_equal_x(tmp_path):
    a = make(tmp_path / "a").embed(["MKUZ"])
    b = make(tmp_path / "b").embed(["MKXX"])
    np.testing.assert_array_equal(a, b)


def test_disk_cache_reused_and_keyed_by_model_and_policy(tmp_path):
    first = make(tmp_path).embed(SEQS)
    again = make(tmp_path)
    again.model.forward = boom  # must not be called on a full cache hit
    np.testing.assert_array_equal(first, again.embed(SEQS))
    assert again.stats.computed == 0 and again.stats.cache_hits == 4
    other = make(tmp_path, long_policy="truncate")
    other.embed(SEQS[:1])
    assert other.stats.cache_hits == 0


def test_long_sequence_policies(tmp_path):
    rng = np.random.default_rng(0)
    long_seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 150))
    trunc = make(tmp_path / "t", long_policy="truncate", max_length=60).embed([long_seq])
    slide = make(tmp_path / "s", long_policy="sliding_window", max_length=60, window_overlap=20).embed([long_seq])
    assert not np.allclose(trunc, slide, atol=1e-4)
    head = make(tmp_path / "h", long_policy="truncate", max_length=60).embed([long_seq[:60]])
    np.testing.assert_allclose(trunc, head, atol=1e-6)
    with pytest.raises(ValueError, match="long_policy"):
        make(tmp_path / "bad", long_policy="whatever")


def test_batch_size_adapts_after_out_of_memory(tmp_path):
    ref = make(tmp_path / "ref").embed(SEQS)
    ex = make(tmp_path / "a", max_tokens_per_batch=100_000, oom_exceptions=(MemoryError_,))
    real = ex.model.forward

    def flaky(*args, **kw):
        if kw["input_ids"].shape[0] > 2:
            raise MemoryError_()
        return real(*args, **kw)

    ex.model.forward = flaky
    np.testing.assert_allclose(ex.embed(SEQS), ref, atol=1e-5)
    assert ex.stats.oom_retries >= 1


def test_clear_error_when_a_single_sequence_does_not_fit(tmp_path):
    ex = make(tmp_path, oom_exceptions=(MemoryError_,))
    ex.model.forward = boom
    with pytest.raises(EmbeddingMemoryError, match="single"):
        ex.embed(SEQS[:1])


def test_sentencepiece_tokenizer_matches_prott5_layout():
    sp = pytest.importorskip("sentencepiece")
    from huggingface_hub import hf_hub_download

    from cafa6.prott5.extractor import SentencePieceTokenizer
    try:
        f = hf_hub_download("Rostlab/prot_t5_xl_half_uniref50-enc", "spiece.model")
    except Exception:
        pytest.skip("spiece.model unavailable offline")
    enc = SentencePieceTokenizer(f)([format_sequence("MKTX"), format_sequence("MK")])
    assert enc["input_ids"][0].tolist() == [19, 14, 11, 23, 1]
    assert enc["input_ids"][1].tolist() == [19, 14, 1, 0, 0]
    assert enc["attention_mask"][1].tolist() == [1, 1, 1, 0, 0]
