
def augment_prompt(question: str, retrieved_text: list[str]) -> str:
    """Build a strict, context-grounded prompt."""

    instructions = """\
Answer using ONLY the provided context.

Rules:
- Be direct, precise, and concise.
- Never use external knowledge or assumptions.
- Preserve exact technical names, function names, API endpoints,
  parameters, values, and file paths.
- Never invent or modify information.
- Answer only what is asked. Do not repeat the question.
- If the answer is not supported by the context, respond exactly:
  "Insufficient context".
- Return only the answer.
"""

    context = "\n\n".join(retrieved_text)

    return (
        f"{instructions}\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER:"
    )
