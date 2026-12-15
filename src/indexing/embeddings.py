import numpy as np
from sentence_transformers import SentenceTransformer
from numpy.typing import NDArray
from functools import lru_cache


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=3)
def get_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = "cpu",
) -> SentenceTransformer:
    """Load a cached sentence-transformer model.

    Args:
        model_name: Model identifier or local model path.
        device: Device passed to the sentence-transformer loader.

    Returns:
        The cached or newly loaded sentence-transformer model.
    """
    return SentenceTransformer(model_name, device=device)


def _split_tokens(
    text: str,
    tokenizer,
    max_token: int
) -> list[str]:
    """Split text into pieces that fit the embedding model's token limit."""
    token_id = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False
    )

    pieces = []

    for i in range(0, len(token_id), max_token):
        pieces_id = token_id[i:i + max_token]

        piece = tokenizer.decode(
            pieces_id,
            skip_special_tokens=True
        )

        pieces.append(piece)

    return pieces


def _embed_overlong(
    text: str,
    model: SentenceTransformer,
    max_token: int,
) -> NDArray[np.float32]:
    """Embed a text exceeding the token limit by averaging piece embeddings.

    Args:
        text: Overlong input text.
        model: Loaded sentence-transformer used for encoding.
        max_token: Maximum tokens per piece.

    Returns:
        A normalized embedding vector for the full text.
    """
    pieces = _split_tokens(text, model.tokenizer, max_token)
    pieces = model.encode(
        pieces,
        batch_size=128,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embedding = np.mean(pieces, axis=0)
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def embed_query(
    question: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> NDArray[np.float32]:
    """Encode one question, averaging normalized pieces if it is too long.

    Args:
        question: Text to embed.
        model_name: Sentence-transformer model used for encoding.

    Returns:
        A normalized embedding with shape ``(1, dimensions)``.
    """
    model = get_embedding_model(model_name)

    tokenizer = model.tokenizer

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    max_token = model.max_seq_length - special_tokens - 4

    tokens = tokenizer.encode(
        question,
        add_special_tokens=True,
        truncation=False
    )
    if len(tokens) > model.max_seq_length:
        embedding = _embed_overlong(question, model, max_token)
        return embedding.reshape(1, -1)

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embedding


def embed_queries(
    questions: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> NDArray[np.float32]:
    """Encode questions in a batch, handling overlong inputs like embed_query

    Short questions are encoded in a single batched call; questions exceeding
    the model's token limit are split and averaged so no content is lost to
    silent truncation.

    Args:
        questions: Query texts to encode.
        model_name: Sentence-transformer model used for encoding.

    Returns:
        A matrix of normalized question embeddings, one row per question.
    """
    model = get_embedding_model(model_name)

    tokenizer = model.tokenizer

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    max_token = model.max_seq_length - special_tokens - 4

    token_lengths = [
        len(tokenizer.encode(q, add_special_tokens=True, truncation=False))
        for q in questions
    ]

    short_idx = [
        i for i, n in enumerate(token_lengths)
        if n <= model.max_seq_length
    ]
    long_idx = [
        i for i, n in enumerate(token_lengths)
        if n > model.max_seq_length
    ]

    result = np.empty(
        (len(questions), model.get_sentence_embedding_dimension()),
        dtype=np.float32,
    )

    if short_idx:
        short_embeddings = model.encode(
            [questions[i] for i in short_idx],
            batch_size=128,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        result[short_idx] = short_embeddings

    for i in long_idx:
        result[i] = _embed_overlong(questions[i], model, max_token)

    return result


def embed_chunks(
    searchable_data: list[str], model: SentenceTransformer
) -> NDArray[np.float32]:
    """Encode indexable texts, combining embeddings for overlong chunks.

    Args:
        searchable_data: Texts prepared for indexing.
        model: Loaded sentence-transformer used for encoding.

    Returns:
        A matrix of float32 embeddings, one row per input text.
    """
    tokenizer = model.tokenizer

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    max_token = model.max_seq_length - special_tokens - 4

    embedded_data = []

    for text in searchable_data:
        tokens = tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
        )

        if len(tokens) > model.max_seq_length:
            pieces = _embed_overlong(text, model, max_token)
        else:
            pieces = model.encode(
                [text],
                batch_size=128,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            pieces = pieces[0]
        embedded_data.append(pieces)

    return np.array(embedded_data, dtype=np.float32)
