from __future__ import annotations

from src.models.models import MinimalSource, RagDataset, StudentSearchResults


def is_relevant(ground_truth: MinimalSource, retrieved: MinimalSource) -> bool:
    """Return True when two source spans refer to the same file region."""
    if ground_truth.file_path != retrieved.file_path:
        return False

    start = max(
        ground_truth.first_character_index,
        retrieved.first_character_index,
    )
    end = min(
        ground_truth.last_character_index,
        retrieved.last_character_index,
    )
    if end < start:
        return False

    overlap = end - start + 1
    truth_length = max(
        ground_truth.last_character_index
        - ground_truth.first_character_index
        + 1,
        1,
    )
    retrieved_length = max(
        retrieved.last_character_index - retrieved.first_character_index + 1,
        1,
    )
    union = truth_length + retrieved_length - overlap
    if union <= 0:
        return False

    iou = overlap / union
    return iou >= 0.05


def recall_at_k(
    ground_truth_sources: list[MinimalSource],
    retrieved_sources: list[MinimalSource],
    k: int,
) -> float:
    """Share of correct sources retrieved within the top-k results."""
    if not ground_truth_sources:
        return 0.0

    top_k = retrieved_sources[:k]
    found = 0
    for source in ground_truth_sources:
        if any(is_relevant(source, candidate) for candidate in top_k):
            found += 1

    return found / len(ground_truth_sources)


def evaluate_search_results(
    student_results: StudentSearchResults,
    ground_truth: RagDataset,
    k: int | None = None,
) -> dict[str, float]:
    """Return average recall@k over the submitted search results."""
    target_k = student_results.k if k is None else k
    truth_by_question: dict[str, list[MinimalSource]] = {}
    for question in ground_truth.rag_questions:
        if hasattr(question, "sources") and question.question_id is not None:
            truth_by_question[question.question_id] = question.sources

    scores: list[float] = []
    for result in student_results.search_results:
        truth_sources = truth_by_question.get(result.question_id, [])
        scores.append(
            recall_at_k(
                truth_sources,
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

    # ! from src.dataset_utils import resolve_dataset_path

    with open(Path(student_search_results_path), "r", encoding="utf-8") as f:
        student_results = StudentSearchResults.model_validate(json.load(f))

    with open(Path(dataset_path), "r", encoding="utf-8") as f:
        ground_truth = RagDataset.model_validate(json.load(f))

    return evaluate_search_results(
        student_results,
        ground_truth,
        k=student_results.k,
    )
