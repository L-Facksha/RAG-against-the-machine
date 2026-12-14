from transformers import AutoModelForCausalLM, AutoTokenizer
from functools import lru_cache


@lru_cache(maxsize=1)
def _gett_model(model_name: str):
    """Load and cache a causal language model and its tokenizer.

    Args:
        model_name: Hugging Face model identifier or local model path.

    Returns:
        The tokenizer and model pair.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model


def generate_answer(prompt: str) -> str:
    """Generate a grounded answer from the provided prompt.

    Args:
        prompt: Complete user prompt including retrieved context.

    Returns:
        Generated text, or the project's fallback response if generation
        fails with a supported model-loading or runtime error.
    """

    try:
        model_name = "Qwen/Qwen3-0.6B"

        tokenizer, model = _gett_model(model_name)

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        chat_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        tokens = tokenizer(chat_prompt, return_tensors="pt")

        output = model.generate(
            **tokens,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            pad_token_id=tokenizer.eos_token_id,
        )

        new_tokens = output[0][tokens["input_ids"].shape[1]:]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        )

        return answer.strip()

    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Model generation unavailable: {exc}")
        return (
            "The available context does not provide enough information "
            "to answer this question."
        )
