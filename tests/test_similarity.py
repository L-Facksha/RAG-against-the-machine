import numpy as np
from scipy.sparse import csr_matrix
from typing import Any
import pytest

from src.retrieval.similarity import rank_documents, rank_semantic


def test_rank_documents_batches_similarity_and_selects_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    similarities = np.array(
        [
            [0.2, 0.9, 0.1],
            [0.8, 0.3, 0.6],
        ]
    )
    calls: list[tuple[int, int]] = []

    def fake_cosine_similarity(
        questions: Any,
        documents: Any,
    ) -> np.ndarray:
        calls.append((questions.shape[0], documents.shape[0]))
        return similarities

    monkeypatch.setattr(
        "src.retrieval.similarity.cosine_similarity",
        fake_cosine_similarity,
    )
    index = {"tf_idf": csr_matrix((3, 2))}

    rankings = rank_documents(csr_matrix((2, 2)), index, k=2)

    assert calls == [(2, 3)]
    assert isinstance(rankings, list)
    np.testing.assert_array_equal(rankings[0], np.array([1, 0]))
    np.testing.assert_array_equal(rankings[1], np.array([0, 2]))


def test_rank_documents_excludes_chunks_with_no_lexical_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    similarities = np.array([[0.0, 0.4, 0.0]])
    monkeypatch.setattr(
        "src.retrieval.similarity.cosine_similarity",
        lambda questions, documents: similarities,
    )
    index = {"tf_idf": csr_matrix((3, 2))}

    rankings = rank_documents(csr_matrix((1, 2)), index, k=3)

    np.testing.assert_array_equal(rankings[0], np.array([1]))


def test_rank_semantic_batches_similarity_and_selects_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    similarities = np.array(
        [
            [0.2, 0.9, 0.1],
            [0.8, 0.3, 0.6],
        ]
    )
    calls: list[tuple[int, int]] = []

    def fake_similarity(
        questions: Any,
        embeddings: Any,
    ) -> np.ndarray:
        calls.append((questions.shape[0], embeddings.shape[0]))
        return similarities

    monkeypatch.setattr(
        "src.retrieval.similarity.calculate_semantic_similarity",
        fake_similarity,
    )

    rankings = rank_semantic(
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((3, 3), dtype=np.float32),
        k=2,
    )

    assert calls == [(2, 3)]
    assert isinstance(rankings, list)
    np.testing.assert_array_equal(rankings[0], np.array([1, 0]))
    np.testing.assert_array_equal(rankings[1], np.array([0, 2]))
