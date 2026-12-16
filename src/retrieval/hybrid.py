from __future__ import annotations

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

    if lexical_weight < 0 or semantic_weight < 0:
        raise ValueError("Weights cannot be negative.")

    if lexical_weight == 0 and semantic_weight == 0:
        raise ValueError("At least one weight must be positive.")

    scores: dict[int, float] = {}
    best_ranks: dict[int, int] = {}

    for ranking, weight in (
        (tfidf_ranking, lexical_weight),
        (semantic_ranking, semantic_weight),
    ):
        if weight == 0:
            continue

        for rank, chunk_ranking in enumerate(ranking, start=1):
            scores[chunk_ranking] = scores.get(chunk_ranking, 0.0) + (
                weight / (c + rank)
            )
            best_ranks[chunk_ranking] = min(
                rank, best_ranks.get(chunk_ranking, rank)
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
        include_text: bool = False
) -> tuple[list[str], list[Chunk]]:
    """Retrieve top-k sources using lexical and semantic rank fusion.

    Args:
        query: Query text to search.
        index: Index containing TF-IDF and semantic representations.
        k: Maximum number of matching chunks to return.
        lexical_weight: Contribution from the lexical ranking.
        semantic_weight: Contribution from the semantic ranking.
        model_name: Embedding model expected by the index.
        include_text: Whether to recover the original text of selected chunks.

    Returns:
        Retrieved source text (if requested) and corresponding chunk metadata
    """
    if index.get("embedding") is None:
        raise ValueError("Semantic index is missing.")
    if index.get("embedding_model") != model_name:
        raise ValueError(
            "The embedding model does not match the saved index. "
            "Rebuild the index before hybrid search."
        )
    query_vector = vectorize_query(query, index['vectorizer'])
    tfidf_ranking = rank_documents(query_vector, index, k)[0]

    query_embedding = embed_query(
        expand_identifiers(query),
        model_name,
    )

    semantic_ranking = rank_semantic(
        query_embedding, index['embedding'], k
    )[0]

    hybrid_result = hybrid_rank(
        tfidf_ranking,
        semantic_ranking,
        lexical_weight=lexical_weight,
        semantic_weight=semantic_weight,
    )

    return retrieve_top_k(
        k,
        np.asarray(hybrid_result, dtype=int),
        index['chunks'],
        include_text=include_text,
    )
