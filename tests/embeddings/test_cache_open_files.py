import numpy as np

from cafa6.embeddings.cache import DiskCache


def test_reading_many_shards_keeps_a_bounded_number_of_open_maps(tmp_path):
    cache = DiskCache(tmp_path)
    cache.MAX_OPEN = 4
    keys = []
    for i in range(20):  # 20 shards of one row each
        cache.put_many([f"k{i}"], np.full((1, 3), i, dtype=np.float16))
        keys.append(f"k{i}")
    for _ in range(2):
        for i, k in enumerate(keys):
            assert cache.get(k).tolist() == [i, i, i]
            assert len(cache._open) <= 4
