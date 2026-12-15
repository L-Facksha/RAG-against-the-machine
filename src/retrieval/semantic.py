from src.chunking.chuncker import Chunk
from src.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_query,
)
from src.retrieval.similarity import rank_semantic
from src.retrieval.retriever import retrieve_top_k


def semantic_search(
        query: str,
        index: dict,
        k: int,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        include_text: bool = False,
) -> tuple[list[str], list[Chunk]]:
    """Retrieve sources using cached query embeddings and indexed vectors.

    Args:
        query: Query text to encode and search.
        index: Persisted semantic index and chunk metadata.
        k: Maximum number of matching chunks to return.
        model_name: Embedding model expected by the index.
        include_text: Whether to recover source text for selected chunks.

    Returns:
        Source text (when requested) and the matching chunk metadata.
    """
    if index.get("embedding") is None:
        raise ValueError("Semantic index is missing.")
    if index.get("embedding_model") != model_name:
        raise ValueError(
            "The embedding model does not match the saved index. "
            "Rebuild the index before semantic search."
        )
    query_embedding = embed_query(query, model_name)

    embedding_similarity = rank_semantic(
        query_embedding, index["embedding"], k
    )[0]

    top_k_semantic, chunks = retrieve_top_k(
        k,
        embedding_similarity,
        index["chunks"],
        include_text,
    )

    return top_k_semantic, chunks
