from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import numpy as np
from numpy.typing import NDArray


def calculate_similarity(question_vector: csr_matrix,
                         tf_idf: csr_matrix) -> np.ndarray:
    similarity = cosine_similarity(question_vector, tf_idf)
    return similarity


def rank_documents(
    question_vector: csr_matrix,
    index: dict,
) -> np.ndarray:
    """Rank indexed chunks by their lexical TF-IDF cosine similarity."""
    scores = calculate_similarity(
        question_vector,
        index["tf_idf"],
    )[0]

    relevant_indices = np.flatnonzero(scores > 0)
    ranked_indices = relevant_indices[
        np.argsort(scores[relevant_indices])[::-1]
    ]
    return ranked_indices


def calculate_semantic_similarity(
        question_embedding: NDArray[np.float32],
        embeddings: NDArray[np.float32]
) -> NDArray[np.float32]:
    similarity = cosine_similarity(question_embedding, embeddings)
    return similarity


def rank_semantic(
        question_embedding: NDArray[np.float32],
        embeddings: NDArray[np.float32],
) -> np.ndarray:
    semantic_score = calculate_semantic_similarity(
        question_embedding, embeddings
    )[0]
    return np.argsort(semantic_score)[::-1]
