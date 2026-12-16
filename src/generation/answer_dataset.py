from pathlib import Path
import json

from tqdm import tqdm

from src.generation.augmentation import augment_prompt
from src.generation.generation import generate_answer
from src.indexing.recover import recover_data
from src.models.models import (
    StudentSearchResults,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
)


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
) -> StudentSearchResultsAndAnswer | None:
    """Generate and save answers for every question in search-result JSON.

    Args:
        student_search_results_path: Input search-results JSON file.
        save_directory: Output directory or explicit output file path.

    Returns:
        Validated search-and-answer results, or ``None`` if input loading
        or validation fails.
    """
    path = Path(Path.cwd() / student_search_results_path)

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dataset = StudentSearchResults.model_validate(data)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        print(f"Error while loading search results: {exc}")
        return None

    answer = []
    for ques in tqdm(dataset.search_results, desc="Generating answers"):
        retrieved_data: list[str] = []
        for retrieve in ques.retrieved_sources:
            retrieved_data.append(
                recover_data(
                    retrieve.file_path,
                    retrieve.first_character_index,
                    retrieve.last_character_index,
                )
            )
        instructions = augment_prompt(ques.question, retrieved_data)
        try:
            generated = generate_answer(instructions)
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                f"Model generation failed for question \
                    '{ques.question_id}': {exc}")
            generated = (
                "The available context does not provide enough"
                "information to answer this question."
            )
        answer.append(MinimalAnswer(
            question_id=ques.question_id,
            question=ques.question,
            answer=generated,
            retrieved_sources=ques.retrieved_sources,
        ))
    student_s_result = StudentSearchResultsAndAnswer(
        search_results=answer,
        k=dataset.k,
    )

    output_path = Path(Path.cwd() / save_directory)
    if output_path.suffix:
        path_for_save = output_path
    else:
        path_for_save = output_path / path.name
    path_for_save.parent.mkdir(parents=True, exist_ok=True)
    with open(path_for_save, "w", encoding="utf-8") as f:
        json.dump(
            student_s_result.model_dump(),
            f,
            indent=4,
            ensure_ascii=False,
        )
    return student_s_result


if __name__ == "__main__":
    result = answer_dataset(
        student_search_results_path="data/output/search_results/\
            UnansweredQuestions/dataset_code_public.json",
        save_directory="data/output/search_results_and_answer/\
            UnansweredQuestions/dataset_docs_public.json"
    )
    print(result)
