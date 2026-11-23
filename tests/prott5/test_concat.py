import numpy as np
import pytest

from cafa6.prott5.concat import concat


def _write(d, ids, x):
    d.mkdir()
    np.save(d / "embeddings.npy", x.astype(np.float16))
    (d / "ids.txt").write_text("\n".join(ids))


def test_concat_joins_columns_in_order(tmp_path):
    a, b = np.arange(6).reshape(3, 2), np.arange(9).reshape(3, 3) + 10
    _write(tmp_path / "a", ["p1", "p2", "p3"], a)
    _write(tmp_path / "b", ["p1", "p2", "p3"], b)
    assert concat(tmp_path / "a", tmp_path / "b", tmp_path / "o") == (3, 5)
    out = np.load(tmp_path / "o" / "embeddings.npy")
    np.testing.assert_array_equal(out, np.concatenate([a, b], axis=1))
    assert (tmp_path / "o" / "ids.txt").read_text() == "p1\np2\np3"


def test_concat_rejects_different_ids(tmp_path):
    _write(tmp_path / "a", ["p1", "p2"], np.zeros((2, 1)))
    _write(tmp_path / "b", ["p2", "p1"], np.zeros((2, 1)))
    with pytest.raises(ValueError):
        concat(tmp_path / "a", tmp_path / "b", tmp_path / "o")
