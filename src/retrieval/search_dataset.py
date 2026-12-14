import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_queries,
)
from src.indexing.recovery import load_index
from src.models.models import (
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
    MinimalSource,
)
from src.retrieval.hybrid import hybrid_rank
from src.retrieval.similarity import rank_documents, rank_semantic
from src.retrieval.text import expand_identifiers


def _rankings_as_list(
    rankings: np.ndarray | list[np.ndarray],
) -> list[np.ndarray]:
    """Normalize single-query and batched rankings to a list of arrays."""
    return rankings if isinstance(rankings, list) else [rankings]


def search_dataset(
    path_dataset: str,
    k: int,
    saved_path: str,
    retrieval_type: str,
    lexical_weight: float = 1.0,
    semantic_weight: float = 0.01,
) -> StudentSearchResults | None:
    """Search a dataset in batches and persist source metadata as JSON.

    Args:
        path_dataset: Path to the question dataset JSON.
        k: Maximum number of sources to retrieve per question.
        saved_path: Output directory or explicit output file path.
        retrieval_type: Retrieval method: ``tfidf``, ``semantic``, or
            ``hybrid``.
        lexical_weight: Lexical contribution to hybrid ranking.
        semantic_weight: Semantic contribution to hybrid ranking.

    Returns:
        Validated search results, or ``None`` if loading or index lookup fails.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if retrieval_type not in ("tfidf", "semantic", "hybrid"):
        raise ValueError(
            "Unknown retrieval type, Choose: tfidf, semantic, or hybrid."
        )
    try:
        path = Path(path_dataset)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dataset = RagDataset.model_validate(data)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error while loading dataset: {exc}")
        return None

    index = load_index()
    if index is None:
        return None

    if retrieval_type in ("tfidf", "hybrid"):
        if index["tf_idf"] is None or index["vectorizer"] is None:
            raise ValueError("TF-IDF index is missing.")

    if retrieval_type in ("semantic", "hybrid"):
        if index["embedding"] is None:
            raise ValueError("Semantic index is missing.")
        if index.get("embedding_model") != DEFAULT_EMBEDDING_MODEL:
            raise ValueError(
                "The embedding model does not match the saved index. "
                "Rebuild the index before semantic search."
            )

    questions = [question.question for question in dataset.rag_questions]
    rankings: list[np.ndarray | list[int]] = []
    if questions:
        if retrieval_type == "tfidf":
            query_vectors = index["vectorizer"].transform(
                [expand_identifiers(question) for question in questions]
            )
            rankings.extend(
                _rankings_as_list(rank_documents(query_vectors, index, k))
            )
        elif retrieval_type == "semantic":
            query_embeddings = embed_queries(questions)
            rankings.extend(
                _rankings_as_list(
                    rank_semantic(query_embeddings, index["embedding"], k)
                )
            )
        else:
            expanded_questions = [
                expand_identifiers(question) for question in questions
            ]
            query_vectors = index["vectorizer"].transform(expanded_questions)
            lexical_rankings = _rankings_as_list(
                rank_documents(query_vectors, index)
            )
            query_embeddings = embed_queries(expanded_questions)
            semantic_rankings = _rankings_as_list(
                rank_semantic(query_embeddings, index["embedding"])
            )
            rankings.extend(
                hybrid_rank(
                    lexical_ranking,
                    semantic_ranking,
                    lexical_weight=lexical_weight,
                    semantic_weight=semantic_weight,
                )[:k]
                for lexical_ranking, semantic_ranking in zip(
                    lexical_rankings,
                    semantic_rankings,
                )
            )

    search_result: list[MinimalSearchResults] = []
    for question, ranked_indices in tqdm(
        zip(dataset.rag_questions, rankings),
        total=len(dataset.rag_questions),
        desc="Searching dataset",
    ):
        sources: list[MinimalSource] = []
        for index_value in ranked_indices[:k]:
            chunk = index["chunks"][int(index_value)]
            sources.append(
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                )
            )
        search_result.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
        )

    student_search = StudentSearchResults(search_results=search_result, k=k)
    output_path = Path(Path.cwd() / saved_path)
    if output_path.suffix:
        path_for_save = output_path
    else:
        file_name = path.name
        path_for_save = output_path / file_name
    path_for_save.parent.mkdir(parents=True, exist_ok=True)
    with open(path_for_save, "w", encoding="utf-8") as f:
        json.dump(student_search.model_dump(), f, indent=4, ensure_ascii=False)

    return student_search


if __name__ == "__main__":
    search_dataset(
        path_dataset=(
            "data/datastes/datasets_public/public/UnansweredQuestions/"
            "dataset_code_public.json"
        ),
        k=5,
        saved_path=(
            "data/output/search_results/UnansweredQuestions/"
            "dataset_code_public.json"
        ),
        retrieval_type="tfidf",
    )
