from pathlib import Path
from src.chunking.chuncker import Chunk, python_chunker, markdown_chunker


def python_indexer(path: str | Path, max_size: int) -> list[Chunk]:
    """Collect chunk metadata for supported files under a directory.

    Args:
        path: Directory recursively searched for source files.
        max_size: Maximum chunk size in characters.

    Returns:
        Chunks from Python, Markdown, and plain-text files.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    source_dir = Path(path)
    if not source_dir.exists():
        raise FileNotFoundError(f"Index directory not found: {source_dir}")

    all_chunks: list[Chunk] = []

    for path_file in source_dir.rglob("*"):
        if path_file.suffix == ".py":
            all_chunks.extend(python_chunker(path_file, max_size))
        elif path_file.suffix == ".md":
            all_chunks.extend(markdown_chunker(path_file, max_size))
        elif path_file.suffix == ".txt":
            all_chunks.extend(markdown_chunker(path_file, max_size))
        else:
            continue

    return all_chunks
