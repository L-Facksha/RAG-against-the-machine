from src.chunking.chuncker import Chunk
from src.indexing.recover import recover_data
import numpy as np


def retrieve_top_k(
    k: int,
    ranked_indices: np.ndarray,
    chunks: list[Chunk],
    include_text: bool = False
) -> tuple[list[str], list[Chunk]]:

    if k <= 0:
        print("ERROR: K must be > 0")
        return [], []

    limit = min(k, len(chunks))
    indices = ranked_indices[:limit]
    chunks_data: list[Chunk] = [
        chunks[index] for index in indices if 0 <= index < len(chunks)
    ]

    retrieve_text: list[str] = []
    if include_text:
        for chunk in chunks_data:
            retrieve_text.append(recover_data(
                chunk.file_path, chunk.first_character_index,
                chunk.last_character_index
            ))

    return retrieve_text, chunks_data
