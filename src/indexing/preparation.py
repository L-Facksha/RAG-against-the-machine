from pathlib import Path

from src.indexing.recover import recover_data, clear_recovery_cache
from src.indexing.indexer import python_indexer
from src.chunking.chuncker import Chunk


def preparation_data(directory: str | Path, max_size: int) -> tuple[
    list[str], list[Chunk]
]:
    """Collect chunk text and metadata for indexing.

    Args:
        directory: Root directory containing source files.
        max_size: Maximum chunk size in characters.

    Returns:
        Parallel lists of recovered chunk text and chunk metadata.
    """
    try:
        source_dir = Path(directory)
        chunks: list[Chunk]
        chunks = python_indexer(source_dir, max_size)
        recovered_data: list[str] = []
        for c in chunks:
            data = recover_data(
                c.file_path, c.first_character_index, c.last_character_index)
            recovered_data.append(data)
        return recovered_data, chunks
    finally:
        clear_recovery_cache()
