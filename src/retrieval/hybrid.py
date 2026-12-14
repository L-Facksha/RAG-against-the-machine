from __future__ import annotations

import math

import numpy as np

from src.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_query,
)
from src.retrieval.query import vectorize_query
from src.retrieval.similarity import rank_documents
from src.retrieval.similarity import rank_semantic
from src.retrieval.retriever import retrieve_top_k
from src.chunking.chuncker import Chunk
from src.retrieval.text import expand_identifiers


def hybrid_rank(
        tfidf_ranking: np.ndarray,
        semantic_ranking: np.ndarray,
        c: int = 60,
        lexical_weight: float = 1.0,
        semantic_weight: float = 0.01,
) -> list[int]:
    """Fuse lexical and semantic rankings using weighted reciprocal rank.

    Args:
        tfidf_ranking: Chunk indices ordered by lexical relevance.
        semantic_ranking: Chunk indices ordered by semantic relevance.
        c: Positive reciprocal-rank smoothing constant.
        lexical_weight: Non-negative contribution from lexical ranking.
        semantic_weight: Non-negative contribution from semantic ranking.

    Returns:
        Unique chunk indices ordered by fused score, with deterministic ties.
    """
    if c <= 0:
        raise ValueError("c must be greater than zero.")
    if (
        not math.isfinite(lexical_weight)
        or not math.isfinite(semantic_weight)
        or lexical_weight < 0
        or semantic_weight < 0
        or lexical_weight + semantic_weight == 0
    ):
        raise ValueError(
            "Ranking weights must be finite and non-negative, and at least "
            "one weight must be positive."
        )

    scores: dict[int, float] = {}
    best_ranks: dict[int, int] = {}

    for ranking, weight in (
        (tfidf_ranking, lexical_weight),
        (semantic_ranking, semantic_weight),
    ):
        if weight == 0:
            continue

        for rank, chunk_value in enumerate(ranking, start=1):
            chunk_index = int(chunk_value)
            scores[chunk_index] = scores.get(chunk_index, 0.0) + (
                weight / (c + rank)
            )
            best_ranks[chunk_index] = min(
                rank, best_ranks.get(chunk_index, rank)
            )

    return sorted(
        scores,
        key=lambda chunk_index: (
            -scores[chunk_index],
            best_ranks[chunk_index],
            chunk_index,
        ),
    )


def hybrid_search(
        query: str,
        index: dict,
        k: int,
        lexical_weight: float = 1.0,
        semantic_weight: float = 0.01,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[str], list[Chunk]]:
    """Retrieve top-k sources using lexical and semantic rank fusion.

    Args:
        query: Query text to search.
        index: Index containing TF-IDF and semantic representations.
        k: Maximum number of matching chunks to return.
        lexical_weight: Contribution from the lexical ranking.
        semantic_weight: Contribution from the semantic ranking.
        model_name: Embedding model expected by the index.

    Returns:
        Empty source text and chunk metadata for the fused top-k ranking.
    """
    if index.get("embedding") is None:
        raise ValueError("Semantic index is missing.")
    if index.get("embedding_model") != model_name:
        raise ValueError(
            "The embedding model does not match the saved index. "
            "Rebuild the index before hybrid search."
        )
    query_vector = vectorize_query(query, index['vectorizer'])
    tfidf_ranking = rank_documents(query_vector, index)

    query_embedding = embed_query(
        expand_identifiers(query),
        model_name,
    )

    semantic_ranking = rank_semantic(
        query_embedding, index['embedding']
    )

    hybrid_result = hybrid_rank(
        tfidf_ranking,
        semantic_ranking,
        lexical_weight=lexical_weight,
        semantic_weight=semantic_weight,
    )

    return retrieve_top_k(k, hybrid_result, index['chunks'])
