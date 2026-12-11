import numpy as np
from sentence_transformers import SentenceTransformer
from numpy.typing import NDArray
from functools import lru_cache


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=3)
def get_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
) -> SentenceTransformer:
    """Load and reuse a sentence-transformer model."""
    return SentenceTransformer(model_name, device=device)


def embed_query(
    question: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> NDArray[np.float32]:
    model = get_embedding_model(model_name)
    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embedding.setflags(write=False)
    return embedding


def embed_chunks(
    searchable_data: list[str], model: SentenceTransformer
) -> NDArray[np.float32]:
    embedded_data = model.encode(
        searchable_data,
        batch_size=128,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return embedded_data
