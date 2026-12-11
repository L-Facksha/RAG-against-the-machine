import json
from pathlib import Path

from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from src.indexing.recovery import load_index
from src.models.models import (
    RagDataset,
    MinimalSource,
    MinimalSearchResults,
    StudentSearchResults,
)
from src.retrieval.similarity import rank_semantic
from src.retrieval.retriever import retrieve_top_k
from src.retrieval.text import expand_identifiers


def semantic_search_dataset(
    path_dataset: str,
    k: int,
    saved_path: str,
):
    """Evaluate semantic-only retrieval on a dataset."""

    path = Path(path_dataset)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dataset = RagDataset.model_validate(data)

    index = load_index()
    if index is None:
        return None

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
    )

    search_results = []

    for ques in tqdm(dataset.rag_questions):
        query_embedding = model.encode(
            [expand_identifiers(ques.question)],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        semantic_ranking = rank_semantic(
            query_embedding,
            index["embedding"],
        )

        _, chunks = retrieve_top_k(
            k,
            semantic_ranking,
            index["chunks"],
        )

        sources = [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            for chunk in chunks
        ]

        search_results.append(
            MinimalSearchResults(
                question_id=ques.question_id,
                question=ques.question,
                retrieved_sources=sources,
            )
        )

    student_search = StudentSearchResults(
        search_results=search_results,
        k=k,
    )

    output_path = Path(saved_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            student_search.model_dump(),
            f,
            indent=4,
            ensure_ascii=False,
        )

    print(f"Saved semantic results to {output_path}")

    return student_search


if __name__ == "__main__":
    semantic_search_dataset(
        path_dataset=(
            "data/datasets/datasets_public/public/AnsweredQuestions/"
            "dataset_docs_public.json"
        ),
        k=5,
        saved_path=(
            "data/output/semantic/dataset_docs_public.json"
        ),
    )
