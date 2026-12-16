from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal
from pydantic import BaseModel

from src.cache import (
    generate_cache_key,
    get_cached_answer,
    save_cached_answer,
)
from src.chunking.chuncker import Chunk
from src.generation.augmentation import augment_prompt
from src.generation.generation import generate_answer
from src.indexing.recovery import load_index
from src.models.models import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
)
from src.retrieval.hybrid import hybrid_search
from src.retrieval.query import vectorize_query
from src.retrieval.retriever import retrieve_top_k
from src.retrieval.semantic import semantic_search
from src.retrieval.similarity import rank_documents
from pathlib import Path

RetrievalType = Literal["tfidf", "semantic", "hybrid"]


class IndexNotFoundError(FileNotFoundError):
    """Raised when the project index has not been built."""


class RagService:
    """Shared RAG operations used by the HTTP API."""

    def __init__(self) -> None:
        self._index: dict[str, Any] | None = None
        self._index_time: float | bool = False

    def get_index(self) -> dict[str, Any]:
        """Load the index once and return a reusable copy."""
        path = Path("data/processed/index.joblib")
        if not path.exists():
            raise IndexNotFoundError(
                "Index was not found. Run the index command first."
            )
        indx_time = path.stat().st_atime

        if self._index is None or indx_time != self._index_time:
            self._index = load_index()
            self._index_time = indx_time

        if self._index is None:
            raise IndexNotFoundError(
                "Index was not found. Run the index command first."
            )
        return self._index

    def search(
        self,
        query: str,
        k: int,
        retrieval_type: RetrievalType,
    ) -> StudentSearchResults:
        """Retrieve sources using the existing retrieval implementations."""
        index = self.get_index()
        cache_key = generate_cache_key(
            f"search:{query}",
            k,
            retrieval_type,
        )
        cached = get_cached_answer(cache_key)
        if cached is not None:
            if isinstance(cached, StudentSearchResults):
                return cached
            return StudentSearchResults.model_validate(cached)

        _, chunks = self._retrieve(
            query, k, retrieval_type, index, include_text=False
        )

        sources = [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            for chunk in chunks
        ]
        result = StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id="query",
                    question=query,
                    retrieved_sources=sources,
                )
            ],
            k=k,
        )
        save_cached_answer(cache_key, result)
        return result

    def answer(
        self,
        query: str,
        k: int,
        retrieval_type: RetrievalType,
    ) -> dict[str, object]:
        """Generate an answer using existing retrieval and augmentation."""
        index = self.get_index()
        cache_key = generate_cache_key(
            f"answer:{query}",
            k,
            retrieval_type,
        )
        cached = get_cached_answer(cache_key)
        if cached is not None:
            if isinstance(cached, Mapping):
                return dict(cached)
            if isinstance(cached, BaseModel):
                return cached.model_dump()
            raise TypeError("Cached answer has an unsupported type.")

        retrieved_text, chunks = self._retrieve(
            query, k, retrieval_type, index, include_text=True
        )

        prompt = augment_prompt(query, retrieved_text)
        generated = generate_answer(prompt)

        result: dict[str, object] = {
            "question": query,
            "retrieved_sources": [
                {
                    "file_path": chunk.file_path,
                    "first_character_index": chunk.first_character_index,
                    "last_character_index": chunk.last_character_index,
                }
                for chunk in chunks
            ],
            "answer": generated,
        }
        save_cached_answer(cache_key, result)
        return result

    @staticmethod
    def _retrieve(
        query: str,
        k: int,
        retrieval_type: RetrievalType,
        index: dict[str, Any],
        include_text: bool = False,
    ) -> tuple[list[str], list[Chunk]]:
        """Dispatch to the existing retrieval implementation."""
        if retrieval_type == "semantic":
            return semantic_search(
                query,
                index,
                k,
                include_text=include_text,
            )
        if retrieval_type == "hybrid":
            return hybrid_search(query, index, k, include_text=include_text)

        vectorized = vectorize_query(query, index["vectorizer"])
        ordered_indices = rank_documents(vectorized, index, k)[0]
        return retrieve_top_k(
            k, ordered_indices, index["chunks"], include_text=include_text
        )
