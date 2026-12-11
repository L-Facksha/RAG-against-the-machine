from pathlib import Path
import json

from tqdm import tqdm

from src.indexing.recovery import load_index
from src.models.models import (
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
    MinimalSource,
)
from src.retrieval.query import vectorize_query
from src.retrieval.retriever import retrieve_top_k
from src.retrieval.semantic import semantic_search
from src.retrieval.similarity import rank_documents
from src.retrieval.hybrid import hybrid_search


def search_dataset(
    path_dataset: str,
    k: int,
    saved_path: str,
    retrieval_type: str,
    lexical_weight: float = 1.0,
    semantic_weight: float = 0.01,
):
    """Search a whole dataset and persist the retrieved sources."""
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

    search_result: list[MinimalSearchResults] = []

    for ques in tqdm(dataset.rag_questions, desc="Searching dataset"):
        minimal_source: list[MinimalSource] = []
        if retrieval_type == "tfidf":
            query_vector = vectorize_query(
                ques.question,
                index["vectorizer"],
            )
            tfidf_ranking = rank_documents(query_vector, index)

            _, chunks = retrieve_top_k(
                k, tfidf_ranking, index["chunks"]
            )
        elif retrieval_type == "semantic":
            _, chunks = semantic_search(
                ques.question,
                index,
                k,
            )
        elif retrieval_type == "hybrid":
            _, chunks = hybrid_search(
                ques.question,
                index,
                k,
                lexical_weight=lexical_weight,
                semantic_weight=semantic_weight,
            )

        if chunks is None:
            continue
        for chunk in chunks:
            source = MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            minimal_source.append(source)
        minimalsearchresult = MinimalSearchResults(
            question_id=ques.question_id,
            question=ques.question,
            retrieved_sources=minimal_source,
        )
        search_result.append(minimalsearchresult)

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
