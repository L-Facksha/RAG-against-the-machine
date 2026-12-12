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
    """Load and reuse a sentence-transformer model."""
    return SentenceTransformer(model_name, device=device)


def _split_tokens(
    text: str,
    tokenizer,
    max_token: int
) -> list[str]:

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

        check_piece_tokens = tokenizer.encode(
            piece,
            add_special_tokens=True,
            truncation=False,
        )

        if len(check_piece_tokens) > tokenizer.model_max_length:
            raise ValueError(
                "A split piece exceeds the model's token limit."
            )

        pieces.append(piece)

    return pieces


def embed_query(
    question: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> NDArray[np.float32]:
    model = get_embedding_model(model_name)

    max_token = model.max_seq_length - 4

    tokenizer = model.tokenizer

    tokens = tokenizer.encode(
        question,
        add_special_tokens=True,
        truncation=False
    )
    if len(tokens) > model.max_seq_length:
        pieces = _split_tokens(question, tokenizer, max_token)
        pieces = model.encode(
            pieces,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        embedding = np.mean(pieces, axis=0)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        embedding = embedding.reshape(1, -1)
        embedding.setflags(write=False)

        return embedding

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embedding.setflags(write=False)

    return embedding


def embed_chunks(
    searchable_data: list[str], model: SentenceTransformer
) -> NDArray[np.float32]:
    tokenizer = model.tokenizer

    max_token = model.max_seq_length - 4

    embedded_data = []

    for i, text in enumerate(searchable_data):
        tokens = tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False,
        )

        if len(tokens) > model.max_seq_length:
            pieces = _split_tokens(text, tokenizer, max_token)
            pieces = model.encode(
                pieces,
                batch_size=128,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            pieces = np.mean(pieces, axis=0)
            pieces = pieces / np.linalg.norm(pieces)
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
