from pathlib import Path

from src.models.models import MinimalSource
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter, MarkdownTextSplitter, Language
)


class Chunk(MinimalSource):
    """Source-file location metadata for one indexed chunk."""

    pass


def python_chunker(path: Path, max_size: int) -> list[Chunk]:
    """Split a Python file into non-overlapping chunks.

    Args:
        path: Python source file to split.
        max_size: Maximum chunk size in characters.

    Returns:
        Chunk metadata with repository-relative paths and character offsets.
    """
    source = path.read_text(encoding="utf-8")

    python_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=max_size,
        chunk_overlap=0,
        add_start_index=True,
    )
    python_docs = python_splitter.create_documents([source])

    chunks: list[Chunk] = []
    for doc in python_docs:
        first_character_index = doc.metadata["start_index"]
        last_character_index = first_character_index + \
            len(doc.page_content) - 1
        repo_root = Path(__file__).resolve().parents[2]
        relative_file_path = path.relative_to(repo_root).as_posix()
        chunks.append(
            Chunk(
                file_path=relative_file_path,
                first_character_index=first_character_index,
                last_character_index=last_character_index,
            )
        )

    return chunks


def markdown_chunker(path: Path, max_size: int) -> list[Chunk]:
    """Split a Markdown or text file into non-overlapping chunks.

    Args:
        path: Prose file to split.
        max_size: Maximum chunk size in characters.

    Returns:
        Chunk metadata with repository-relative paths and character offsets.
    """
    source = path.read_text(encoding="utf-8")

    markdown_spliter = MarkdownTextSplitter(
        chunk_size=max_size,
        chunk_overlap=0,
        add_start_index=True
    )
    md_content = markdown_spliter.create_documents([source])
    chunks: list[Chunk] = []

    for content in md_content:
        first_character_index = content.metadata['start_index']
        last_character_index = first_character_index + \
            len(content.page_content) - 1

        repo_root = Path(__file__).resolve().parents[2]
        relative_file_path = path.relative_to(repo_root).as_posix()
        chunks.append(
            Chunk(
                file_path=relative_file_path,
                first_character_index=first_character_index,
                last_character_index=last_character_index,
            )
        )

    return chunks
