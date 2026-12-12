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
) -> tuple[list[str], list[Chunk]]:
    """Retrieve sources using cached query embeddings and indexed vectors."""
    if index.get("embedding") is None:
        raise ValueError("Semantic index is missing.")
    if index.get("embedding_model") != model_name:
        raise ValueError(
            "The embedding model does not match the saved index. "
            "Rebuild the index before semantic search."
        )
    query_embedding = embed_query(query, model_name)

    embedding_similarity = rank_semantic(
        query_embedding, index["embedding"]
    )
    top_k_semantic, chunks = retrieve_top_k(
        k,
        embedding_similarity,
        index["chunks"],
        True,
    )

    return top_k_semantic, chunks
