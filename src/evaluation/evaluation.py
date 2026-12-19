from src.models.models import MinimalSource, RagDataset, StudentSearchResults


def _is_relevant(source: MinimalSource, retrieved: MinimalSource) -> bool:
    """Return True when two source spans refer to the same file region."""

    if source.file_path != retrieved.file_path:
        return False

    start = max(
        source.first_character_index,
        retrieved.first_character_index,
    )
    end = min(
        source.last_character_index,
        retrieved.last_character_index,
    )
    if end < start:
        return False

    overlap = end - start + 1
    source_length = max(
        source.last_character_index
        - source.first_character_index
        + 1,
        1,
    )
    retrieved_length = max(
        retrieved.last_character_index - retrieved.first_character_index + 1,
        1,
    )
    union = source_length + retrieved_length - overlap
    if union <= 0:
        return False

    iou = overlap / union
    return iou >= 0.05


def question_recall(
    smae_sources: list[MinimalSource],
    retrieved_sources: list[MinimalSource],
    k: int,
) -> float:
    """Share of correct sources retrieved within the top-k results."""

    if not smae_sources:
        return 0.0

    top_k = retrieved_sources[:k]
    found = 0
    for source in smae_sources:
        if any(_is_relevant(source, candidate) for candidate in top_k):
            found += 1

    return found / len(smae_sources)


def _evaluate_search_results(
    student_results: StudentSearchResults,
    answe_datasets: RagDataset,
    k: int | None = None,
) -> dict[str, float]:
    """Return average recall@k over the submitted search results."""

    target_k = student_results.k if k is None else k
    question_wit_source: dict[str, list[MinimalSource]] = {}
    for question in answe_datasets.rag_questions:
        if hasattr(question, "sources") and question.question_id is not None:
            question_wit_source[question.question_id] = question.sources

    scores: list[float] = []
    for result in student_results.search_results:
        same_sources = question_wit_source.get(result.question_id, [])
        scores.append(
            question_recall(
                same_sources,
                result.retrieved_sources,
                target_k,
            )
        )

    if not scores:
        return {f"Recall@{target_k}": 0.0}

    return {f"Recall@{target_k}": sum(scores) / len(scores)}


def evaluate_dataset(
    student_search_results_path: str,
    dataset_path: str,
) -> dict[str, float]:
    """Load the student results and compare them to ground truth."""
    import json
    from pathlib import Path

    with open(Path(student_search_results_path), "r", encoding="utf-8") as f:
        student_results = StudentSearchResults.model_validate(json.load(f))

    with open(Path(dataset_path), "r", encoding="utf-8") as f:
        answer_datasets = RagDataset.model_validate(json.load(f))

    return _evaluate_search_results(
        student_results,
        answer_datasets,
        k=student_results.k,
    )
