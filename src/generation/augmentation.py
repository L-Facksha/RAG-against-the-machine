SYSTEM_INSTRUCTION = (
    "You are a technical assistant analyzing the vLLM codebase. "
    "Answer using only the provided evidence. "
    "Preserve exact variable names, function names, and file paths. "
    "If the question asks about a boolean expression, list every condition. "
    "If the evidence is insufficient, clearly say so. "
    "Be concise and directly answer the question."
)


def augment_prompt(
    question: str,
    retrieved_text: list[str],
) -> str:
    """Build the evidence-and-question portion of the prompt."""

    context = "\n\n".join(
        text for text in retrieved_text if text.strip()
    )

    return (
        f"EVIDENCE:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:"
    )
