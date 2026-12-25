from __future__ import annotations

import numpy as np
import pytest

from sketch2photo.serving.store import InMemoryPhotoIndex


def test_in_memory_index_ranks_most_similar_first() -> None:
    embeddings = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]], dtype=np.float32
    )
    index = InMemoryPhotoIndex(embeddings, ["a", "b", "c"], styles=[0, 1, 2])
    hits = index.search(np.array([1.0, 0.1, 0.0], dtype=np.float32), top_k=3)
    assert [h.identity for h in hits] == ["a", "c", "b"]
    assert hits[0].similarity == pytest.approx(0.995, abs=1e-2)
    assert hits[0].style == 0
    assert hits[2].style == 1


def test_search_normalises_unnormalised_query() -> None:
    index = InMemoryPhotoIndex(np.array([[1.0, 0.0]], dtype=np.float32), ["a"])
    hit = index.search(np.array([5.0, 0.0], dtype=np.float32), top_k=1)[0]
    assert hit.similarity == pytest.approx(1.0)
