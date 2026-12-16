from functools import lru_cache

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.tokenization_utils_base import BatchEncoding
from typing import Any, cast

from src.generation.augmentation import SYSTEM_INSTRUCTION


MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 256


@lru_cache(maxsize=1)
def _load_model() -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    """Load the tokenizer and model once."""

    return (
        AutoTokenizer.from_pretrained(MODEL_NAME),
        AutoModelForCausalLM.from_pretrained(MODEL_NAME),
    )


def _encode(prompt: str, tokenizer: PreTrainedTokenizerBase) -> BatchEncoding:
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": prompt},
    ]
    chat = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(chat, str):
        raise ValueError("Chat template did not produce a text prompt.")
    return cast(BatchEncoding, tokenizer(chat, return_tensors="pt"))


def _fit_prompt(
    prompt: str,
    tokenizer: PreTrainedTokenizerBase,
    token_limit: int,
) -> BatchEncoding:
    """Trim low-priority evidence while preserving the question."""
    head, marker, tail = prompt.partition("EVIDENCE:\n")
    evidence, question_marker, question = tail.partition("\n\nQUESTION:\n")
    if not marker or not question_marker:
        raise ValueError("Prompt must contain evidence and question sections.")

    while True:
        tokens = _encode(
            head + marker + evidence + question_marker + question,
            tokenizer,
        )
        if tokens["input_ids"].shape[1] <= token_limit:
            return tokens
        if not evidence:
            raise ValueError("Question exceeds the model input token budget.")
        evidence = evidence[:len(evidence) * 3 // 4]


def generate_answer(prompt: str) -> str:
    """Generate a concise answer using only the supplied evidence."""
    try:
        tokenizer, model = _load_model()
        token_limit = model.config.max_position_embeddings - MAX_NEW_TOKENS
        tokens = _fit_prompt(prompt, tokenizer, token_limit)

        output = cast(Any, model).generate(
            **tokens,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_tokens = output[0][tokens["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if not isinstance(answer, str):
            raise ValueError("Tokenizer did not produce a text answer.")
        return answer.strip()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Model generation unavailable: {exc}")
        return (
            "The available context does not provide enough information "
            "to answer this question."
        )
