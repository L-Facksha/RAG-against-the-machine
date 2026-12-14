from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from src.indexing.preparation import preparation_data
from src.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_chunks,
    get_embedding_model,
)
from src.chunking.chuncker import Chunk
from src.retrieval.text import expand_identifiers
from scipy.sparse import csr_matrix
from numpy.typing import NDArray
import numpy as np


def vectorize_data(
    directory: str | Path, max_size: int, retrieval_type: str) -> tuple[
    csr_matrix | None,
    FeatureUnion | None,
    list[Chunk],
    NDArray[np.float32] | None,
]:
    """Build the lexical and/or semantic index for a source directory.

    Args:
        directory: Root directory containing source files.
        max_size: Maximum chunk size in characters.
        retrieval_type: Index components to build: ``tfidf``, ``semantic``,
            or ``hybrid``.

    Returns:
        TF-IDF matrix, fitted vectorizer, chunk metadata, and embeddings.

    Raises:
        ValueError: If ``retrieval_type`` is not supported.
    """
    source_dir = Path(directory)

    if retrieval_type not in ("tfidf", "semantic", "hybrid"):
        raise ValueError(
            "Unknown retrieval type, Choose: tfidf, semantic, or hybrid."
        )

    tf_idf = None
    vectorizer = None
    embedding = None

    recovered_data, chunks = preparation_data(source_dir, max_size)

    searchable_data = [
        expand_identifiers(
            f"{chunk.file_path.replace('/', ' ')}\n{text}"
        )
        for chunk, text in zip(chunks, recovered_data)
    ]

    if retrieval_type in ("tfidf", "hybrid"):
        vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        max_df=0.98,
                    ),
                ),
                (
                    "character",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        max_features=250_000,
                        sublinear_tf=True,
                    ),
                ),
            ],
            transformer_weights={
                "word": 1.0,
                "character": 0.45,
            },
        )

        tf_idf = vectorizer.fit_transform(searchable_data)

    if retrieval_type in ("semantic", "hybrid"):
        model = get_embedding_model(DEFAULT_EMBEDDING_MODEL)
        embedding = embed_chunks(searchable_data, model)

    return tf_idf, vectorizer, chunks, embedding
