from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import numpy as np
from numpy.typing import NDArray


def _rank_score_row(
    scores: np.ndarray,
    k: int,
    minimum_score: float | None = None,
) -> np.ndarray:
    """Rank one score row, optionally filtering and limiting candidates."""

    candidate_indices = np.arange(scores.size)
    if minimum_score is not None:
        candidate_indices = candidate_indices[scores > minimum_score]
    if candidate_indices.size == 0:
        return np.array([], dtype=int)

    candidate_scores = scores[candidate_indices]
    k = min(k, candidate_scores.size)
    top_positions = np.argpartition(candidate_scores, -k)[-k:]
    order = top_positions[
        np.argsort(candidate_scores[top_positions])[::-1]
    ]

    return candidate_indices[order]


def rank_documents(
    question_vector: csr_matrix,
    index: dict,
    k: int,
) -> list[np.ndarray]:
    """Rank chunks by lexical cosine similarity for one or more queries.

    Args:
        question_vector: Sparse TF-IDF query vector or batch of vectors.
        index: Index mapping containing the document TF-IDF matrix.
        k: Optional maximum number of ranked chunks per query.

    Returns:
        One index array for a single query, or a list of arrays for a batch.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    similarity = cosine_similarity(question_vector, index["tf_idf"])
    rankings = [
        _rank_score_row(scores, k, minimum_score=0.0)
        for scores in similarity
    ]
    return rankings


def rank_semantic(
        question_embedding: NDArray[np.float32],
        embeddings: NDArray[np.float32],
        k: int,
) -> list[np.ndarray]:
    """Rank chunks by semantic cosine similarity for one or more queries.

    Args:
        question_embedding: Query embedding or batch of query embeddings.
        embeddings: Matrix of indexed chunk embeddings.
        k: Optional maximum number of ranked chunks per query.

    Returns:
        One index array for a single query, or a list of arrays for a batch.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    similarities = cosine_similarity(
        question_embedding, embeddings
    )
    rankings = [
        _rank_score_row(scores, k)
        for scores in similarities
    ]
    return rankings
