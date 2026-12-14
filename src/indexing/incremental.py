from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TypedDict

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.chunking.chuncker import (
    Chunk,
    markdown_chunker,
    python_chunker,
)
from src.indexing.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    embed_chunks,
    get_embedding_model,
)
from src.indexing.recover import recover_data
from src.indexing.recovery import load_index
from src.retrieval.text import expand_identifiers


class ChangeSet(TypedDict):
    """File changes and content hashes used to update an index."""

    new: list[str]
    changed: list[str]
    unchanged: list[str]
    removed: list[str]
    hashes: dict[str, str]


def _repository_root() -> Path:
    """Return the root directory of this repository."""
    return Path(__file__).resolve().parents[2]


def _repository_path(path: Path) -> str:
    """Convert a repository file path to a POSIX-style relative path."""
    return path.relative_to(_repository_root()).as_posix()


def hash_files(source_dir: Path) -> dict[str, str]:
    """Hash supported source files beneath ``source_dir`` with SHA-256."""
    hashes: dict[str, str] = {}
    for path in source_dir.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".md", ".txt"):
            hashes[_repository_path(path)] = hashlib.sha256(
                path.read_bytes()).hexdigest()
    return hashes


def detect_change() -> ChangeSet:
    """Compare current source-file hashes with those in the saved index.

    Returns:
        Paths grouped as new, changed, unchanged, and removed, plus new hashes.

    Raises:
        FileNotFoundError: If the corpus directory or saved index is missing.
    """
    repo_root = _repository_root()
    source_dir = repo_root / "data" / "raw"
    if not source_dir.exists():
        raise FileNotFoundError(
            f"Source directory not found: {source_dir}"
        )

    index = load_index()
    if index is None:
        raise FileNotFoundError(
            "Index was not found, run the full index command first"
        )

    old_hashes: dict[str, str] = {}
    for path, hash in index.get("file_hashes", {}).items():
        old_hashes[str(path)] = str(hash)

    new_hashes = hash_files(source_dir)
    new_paths = set(new_hashes)
    old_paths = set(old_hashes)

    return {
        "new": list(new_paths - old_paths),
        "changed": [
            path
            for path in new_paths & old_paths
            if old_hashes[path] != new_hashes[path]
        ],
        "unchanged": [
            path
            for path in new_paths & old_paths
            if old_hashes[path] == new_hashes[path]
        ],
        "removed": list(old_paths - new_paths),
        "hashes": new_hashes
    }


def _create_vectorizer() -> FeatureUnion:
    """Create the configured word and character TF-IDF feature union."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    max_df=0.98,
                ),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=250_000,
                    sublinear_tf=True,
                ),
            ),
        ],
        transformer_weights={
            "word": 1.0,
            "character": 0.45,
        },
    )


def incremental_indexing(
    max_size: int = 2000,
    retrieval_type: str = "tfidf",
) -> bool:
    """Update the persisted index for changed, new, and removed files.

    Args:
        max_size: Maximum chunk size in characters.
        retrieval_type: Index type: ``tfidf``, ``semantic``, or ``hybrid``.

    Returns:
        Whether the incremental update or required full rebuild succeeded.
    """

    from src.indexing.dump_index import save_index

    if max_size <= 0:
        print("ERROR: max_chunk_size must be greater than zero.")
        return False
    if retrieval_type not in ("tfidf", "semantic", "hybrid"):
        print(
            "ERROR: Unknown retrieval type. "
            "Choose: tfidf, semantic, or hybrid."
        )
        return False

    index = load_index()
    if index is None:
        print("ERROR: No index found. Run the full index command first.")
        return False

    needs_tf_idf = retrieval_type in ("tfidf", "hybrid")
    missing_tf_idf = (
        needs_tf_idf
        and (
            index.get("tf_idf") is None
            or index.get("vectorizer") is None
        )
    )
    needs_embedding = retrieval_type in ("semantic", "hybrid")
    missing_embedding = (
        needs_embedding
        and (
            index.get("embedding") is None
            or index.get("embedding_model") != DEFAULT_EMBEDDING_MODEL
        )
    )
    if missing_tf_idf or missing_embedding:
        print(
            "Retrieval type differs from the existing index; "
            "performing a full rebuild."
        )
        return save_index(
            _repository_root() / "data" / "raw",
            max_size,
            retrieval_type,
        )

    try:
        changes = detect_change()
        if not (
            changes["new"]
            or changes["changed"]
            or changes["removed"]
        ):
            print("Index is already up to date.")
            return True

        paths_need_rebuild = set(changes["removed"] + changes["changed"])
        kept_indices = [
            i
            for i, chunk in enumerate(index["chunks"])
            if chunk.file_path not in paths_need_rebuild
        ]
        kept_chunks: list[Chunk] = [
            index["chunks"][i] for i in kept_indices
        ]

        old_embeddings = index.get("embedding")
        kept_embeddings: NDArray[np.float32] | None = None
        if (
            old_embeddings is not None
            and retrieval_type in ("semantic", "hybrid")
        ):
            kept_embeddings = old_embeddings[kept_indices]

        files_to_process = changes["new"] + changes["changed"]
        new_chunks: list[Chunk] = []
        repo_root = _repository_root()

        for file_path_string in files_to_process:
            file_path = repo_root / file_path_string
            if file_path.suffix == ".py":
                new_chunks.extend(python_chunker(file_path, max_size))
            elif file_path.suffix in (".md", ".txt"):
                new_chunks.extend(markdown_chunker(file_path, max_size))

        updated_chunks = kept_chunks + new_chunks

        updated_embeddings: NDArray[np.float32] | None = None
        if retrieval_type in ("semantic", "hybrid"):
            if new_chunks:
                new_texts = [
                    recover_data(
                        chunk.file_path,
                        chunk.first_character_index,
                        chunk.last_character_index,
                    )
                    for chunk in new_chunks
                ]
                model = get_embedding_model(DEFAULT_EMBEDDING_MODEL)
                new_embeddings = embed_chunks(new_texts, model)
                if kept_embeddings is not None and len(kept_embeddings):
                    updated_embeddings = np.concatenate(
                        [kept_embeddings, new_embeddings],
                        axis=0,
                    )
                else:
                    updated_embeddings = new_embeddings
            elif kept_embeddings is not None:
                updated_embeddings = kept_embeddings

        updated_tf_idf = None
        vectorizer = None
        if retrieval_type in ("tfidf", "hybrid"):
            if updated_chunks:
                updated_texts = [
                    recover_data(
                        chunk.file_path,
                        chunk.first_character_index,
                        chunk.last_character_index,
                    )
                    for chunk in updated_chunks
                ]
                searchable_data = [
                    expand_identifiers(
                        f"{chunk.file_path.replace('/', ' ')}\n{text}"
                    )
                    for chunk, text in zip(updated_chunks, updated_texts)
                ]
                vectorizer = _create_vectorizer()
                updated_tf_idf = vectorizer.fit_transform(searchable_data)

        updated_index = {
            "tf_idf": updated_tf_idf,
            "vectorizer": vectorizer,
            "chunks": updated_chunks,
            "embedding": updated_embeddings,
            "embedding_model": (
                DEFAULT_EMBEDDING_MODEL
                if updated_embeddings is not None
                else None
            ),
            "file_hashes": changes["hashes"],
        }

        processed_dir = repo_root / "data" / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            updated_index,
            processed_dir / "index.joblib",
        )
        print(
            "Incremental index updated: "
            f"{len(changes['new'])} new, "
            f"{len(changes['changed'])} changed, "
            f"{len(changes['removed'])} removed."
        )
        return True
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR while updating index: {exc}")
        return False
