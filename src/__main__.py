from pathlib import Path
from typing import cast

import fire
from functools import lru_cache

from src.evaluation.evaluation import evaluate_dataset
from src.generation.answer_dataset import (answer_dataset,
                                           augment_prompt, generate_answer)
from src.indexing.dump_index import save_index
from src.indexing.incremental import incremental_indexing
from src.indexing.recovery import load_index
from src.models.models import (
    MinimalSource,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retrieval.query import vectorize_query
from src.retrieval.retriever import retrieve_top_k
from src.retrieval.search_dataset import search_dataset
from src.retrieval.similarity import rank_documents
from src.retrieval.hybrid import hybrid_search
from src.retrieval.semantic import semantic_search
from src.cache import (
    cache,
    get_cached_answer,
    save_cached_answer,
    generate_cache_key,
    generate_answer_dataset_cache_key,
    generate_search_dataset_cache_key
)


class CLI:
    """Fire commands for indexing, retrieval, generation, and evaluation."""

    def index(
        self,
        max_chunk_size: int = 2000,
        retrieval_type: str = "tfidf",
        incremental: bool = False,
    ) -> str:

        """Build the index using the selected retrieval method."""

        repo_root = Path.cwd()

        if incremental and load_index() is not None:
            check = incremental_indexing(max_chunk_size, retrieval_type)
        else:
            check = save_index(
                str(repo_root / "data" / "raw"),
                max_chunk_size,
                retrieval_type,
            )
        if not check:
            return "Indexing failed. Check the error message above"

        cache.clear()

        return "Index built successfully."

    def search(
        self,
        query: str, k: int = 5,
        retrieval_type: str = "tfidf",
    ) -> StudentSearchResults | None:

        """Return the top-k retrieved sources for a single query."""
        try:
            if not query or not query.strip():
                raise ValueError("Query cannot be empty.")
            if k <= 0:
                raise ValueError("k must be > 0.")

            cache_key = generate_cache_key(
                f"search:{query}", k, retrieval_type)
            cache_result = get_cached_answer(cache_key)

            if isinstance(cache_result, StudentSearchResults):
                print("Cached search results found. Skipping retrieval.\n")
                return cache_result

            index = load_index()
            if index is None:
                raise FileNotFoundError(
                    "Index was not found. Run the index command first."
                )

            if retrieval_type == "tfidf":
                vectorized = vectorize_query(query, index["vectorizer"])
                ordered_indices = rank_documents(vectorized, index, k)[0]
                _, chunks = retrieve_top_k(
                    k, ordered_indices, index["chunks"], include_text=False
                )
            elif retrieval_type in ("semantic", "hybrid"):
                if retrieval_type == "semantic":
                    _, chunks = semantic_search(
                        query, index, k
                    )
                elif retrieval_type == "hybrid":
                    _, chunks = hybrid_search(
                        query, index, k, include_text=False
                    )
            else:
                raise ValueError(
                    "Unknown retrieval type, Choose: tfidf, semantic,"
                    "or hybrid."
                )

            retrieved_sources: list[MinimalSource]
            retrieved_sources = [
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                )
                for chunk in chunks
            ]
            student_search_result = StudentSearchResults(
                search_results=[
                    MinimalSearchResults(
                        question_id="query",
                        question=query,
                        retrieved_sources=retrieved_sources,
                    )
                ],
                k=k,
            )
            save_cached_answer(cache_key, student_search_result)
            return student_search_result
        except Exception as e:
            print(f"ERORR: {e}")
            return None

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 5,
        save_directory: str = "data/output/search_results",
        retrieval_type: str = "tfidf",
        lexical_weight: float = 1.0,
        semantic_weight: float = 0.01,
    ) -> str:
        """Search a dataset and save the results as JSON."""
        if k <= 0:
            raise ValueError("k must be > 0.")

        if retrieval_type not in ("tfidf", "semantic", "hybrid"):
            return (
                "Unknown retrieval type. Choose: tfidf, semantic, or hybrid."
            )

        if not Path(dataset_path).is_file():
            return f"Dataset file not found: {dataset_path}"

        cache_key = generate_search_dataset_cache_key(
            dataset_path,
            k,
            save_directory,
            retrieval_type,
            lexical_weight,
            semantic_weight,
        )
        cache_result = get_cached_answer(cache_key)

        output_file = Path(save_directory)
        if not output_file.suffix:
            output_file /= Path(dataset_path).name

        if cache_result is not None and output_file.is_file():
            print("Cached dataset search found. Skipping retrieval.\n")
            return f"Saved search results to {save_directory}"

        result = search_dataset(
            dataset_path,
            k,
            save_directory,
            retrieval_type,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
        )

        if result is None:
            return "Search was not completed; see the error above."

        save_cached_answer(cache_key, result.model_dump())

        return f"Saved search results to {save_directory}"

    @lru_cache(maxsize=None)
    def answer(
        self,
        query: str,
        k: int = 5,
        retrieval_type: str = "tfidf",
    ) -> dict | None:

        """Answer a single question using the top-k retrieved context."""
        try:
            if not query or not query.strip():
                raise ValueError("Query cannot be empty.")
            if type(k) is not int:
                raise ValueError("k should be a number.")
            if k <= 0:
                raise ValueError("k must be > 0.")

            if retrieval_type not in ("tfidf", "semantic", "hybrid"):
                raise ValueError(
                    "Unknown retrieval type, Choose: tfidf, semantic,"
                    "or hybrid."
                )

            cache_key = generate_cache_key(
                f"answer:{query}", k, retrieval_type
            )
            cached_result = get_cached_answer(cache_key)

            if isinstance(cached_result, dict):
                print(
                    "Cached answer found. Skipping retrieval and generation.\n"
                )
                return cached_result

            index = load_index()
            if index is None:
                raise FileNotFoundError(
                    "Index was not found. Run the index command first."
                )

            if retrieval_type in ("hybrid", "semantic"):
                if retrieval_type == "hybrid":
                    retrieved_text, chunks = hybrid_search(
                        query, index, k, include_text=True
                    )
                else:
                    retrieved_text, chunks = semantic_search(
                        query,
                        index,
                        k,
                        include_text=True,
                    )
            else:
                vectorized = vectorize_query(query, index["vectorizer"])
                ordered_indices = rank_documents(vectorized, index, k)[0]
                retrieved_text, chunks = retrieve_top_k(
                    k,
                    ordered_indices,
                    index["chunks"],
                    include_text=True,
                )

            instruction = augment_prompt(query, retrieved_text)

            generation_successful = True
            if not any(text.strip() for text in retrieved_text):
                generated = "Insufficient context"
            else:
                try:
                    generated = generate_answer(instruction)
                except (OSError, RuntimeError, ValueError) as exc:
                    generation_successful = False
                    print(
                        f"Model generation failed for question '{query}': "
                        f"{exc}"
                    )
                    generated = (
                        "The available context does not provide enough "
                        "information to answer this question."
                    )

            question_result = {
                "question": query,
                "retrieved_sources": [
                    {
                        'file_path': chunk.file_path,
                        'first_character_index': chunk.first_character_index,
                        'last_character_index': chunk.last_character_index,
                    }
                    for chunk in chunks
                ],
                "answer": generated
            }

            if generation_successful:
                save_cached_answer(cache_key, question_result)
            return question_result
        except Exception as e:
            print(f"ERROR: {e}")
            return None

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> StudentSearchResultsAndAnswer | None:
        """Generate answers for a dataset using prior search results."""

        if not Path(student_search_results_path).is_file():
            print(f"Dataset file not found: {student_search_results_path}")
            return None

        cache_key = generate_answer_dataset_cache_key(
            student_search_results_path, save_directory
        )
        cache_result = get_cached_answer(cache_key)

        output_file = Path(save_directory)
        if not output_file.suffix:
            output_file /= Path(student_search_results_path).name

        if cache_result is not None and output_file.is_file():
            try:
                cache_result = cast(
                    StudentSearchResultsAndAnswer,
                    StudentSearchResultsAndAnswer.model_validate(cache_result),
                )
            except (ValueError, TabError):
                pass
            else:
                print("Cached dataset answers found. Skipping generation.\n")
                return cache_result
        try:
            result = answer_dataset(
                student_search_results_path, save_directory
            )
            if result is None:
                raise ValueError(
                    "Unable to generate answers for the supplied dataset."
                )
            save_cached_answer(cache_key, result.model_dump())
            return result

        except Exception as e:
            print(f"ERROR: {e}")
            return None

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> dict[str, float] | dict[str, str]:
        """Compute recall for a dataset against ground truth."""
        try:
            return evaluate_dataset(student_search_results_path, dataset_path)
        except (FileNotFoundError, ValueError) as exc:
            return {"error": str(exc)}


if __name__ == "__main__":
    try:
        fire.Fire(CLI)
    except Exception as e:
        print(e)
