from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import numpy as np
from numpy.typing import NDArray


def _rank_score_row(
    scores: np.ndarray,
    k: int | None,
    positive_only: bool,
) -> np.ndarray:
    """Rank one score row, optionally filtering and limiting candidates."""
    if positive_only:
        indices = np.flatnonzero(scores > 0)
    else:
        indices = np.arange(scores.size)

    candidate_scores = scores[indices]
    if k is None or k >= indices.size:
        order = np.argsort(candidate_scores)[::-1]
    else:
        top_positions = np.argpartition(candidate_scores, -k)[-k:]
        order = top_positions[
            np.argsort(candidate_scores[top_positions])[::-1]
        ]

    return indices[order]


def rank_documents(
    question_vector: csr_matrix,
    index: dict,
    k: int | None = None,
) -> np.ndarray | list[np.ndarray]:
    """Rank chunks by lexical cosine similarity for one or more queries.

    Args:
        question_vector: Sparse TF-IDF query vector or batch of vectors.
        index: Index mapping containing the document TF-IDF matrix.
        k: Optional maximum number of ranked chunks per query.

    Returns:
        One index array for a single query, or a list of arrays for a batch.
    """
    if k is not None and k <= 0:
        raise ValueError("k must be greater than zero.")

    similarity = cosine_similarity(question_vector, index["tf_idf"])
    rankings = [
        _rank_score_row(scores, k, positive_only=True)
        for scores in similarity
    ]
    return rankings[0] if len(rankings) == 1 else rankings


def calculate_semantic_similarity(
        question_embedding: NDArray[np.float32],
        embeddings: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Calculate cosine similarities between query and indexed embeddings."""
    similarity = cosine_similarity(question_embedding, embeddings)
    return similarity


def rank_semantic(
        question_embedding: NDArray[np.float32],
        embeddings: NDArray[np.float32],
        k: int | None = None,
) -> np.ndarray | list[np.ndarray]:
    """Rank chunks by semantic cosine similarity for one or more queries.

    Args:
        question_embedding: Query embedding or batch of query embeddings.
        embeddings: Matrix of indexed chunk embeddings.
        k: Optional maximum number of ranked chunks per query.

    Returns:
        One index array for a single query, or a list of arrays for a batch.
    """
    if k is not None and k <= 0:
        raise ValueError("k must be greater than zero.")

    similarities = calculate_semantic_similarity(
        question_embedding, embeddings
    )
    rankings = [
        _rank_score_row(scores, k, positive_only=False)
        for scores in similarities
    ]
    return rankings[0] if len(rankings) == 1 else rankings
