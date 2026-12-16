from src.indexing.vectorizer import vectorize_data
from pathlib import Path
import joblib
from src.indexing.embeddings import DEFAULT_EMBEDDING_MODEL
from src.indexing.incremental import hash_files


def save_index(
    directory: Path | str,
    max_size: int,
    retrieval_type: str = "tfidf",
) -> bool:
    """Build and persist an index for the selected retrieval method.

    Args:
        directory: Root directory containing source files.
        max_size: Maximum chunk size in characters.
        retrieval_type: Index type: ``tfidf``, ``semantic``, or ``hybrid``.

    Returns:
        Whether index creation and persistence completed successfully.
    """
    raw_dir = Path(directory)

    try:
        if retrieval_type not in ("tfidf", "hybrid", "semantic"):
            raise ValueError(
                "Unknown retrieval type, Choose: tfidf, semantic, or hybrid."
            )

        tf_idf, vectorizer, chunks, embedding = vectorize_data(
            raw_dir, max_size, retrieval_type
        )
        file_hashes: dict[str, str] = {}
        file_hashes = hash_files(raw_dir)

        index = {
            'tf_idf': tf_idf,
            'vectorizer': vectorizer,
            'chunks': chunks,
            'embedding': embedding,
            'embedding_model': (
                DEFAULT_EMBEDDING_MODEL if embedding is not None else None
            ),
            'file_hashes': file_hashes
        }

        processed_dir = Path('data/processed')
        processed_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(index, processed_dir / 'index.joblib')

    except Exception as e:
        print(f"ERROR from save index: {e}")
        return False
    return True


def main() -> None:
    """Build the default TF-IDF index from ``data/raw``."""
    repo_root = Path.cwd()
    directory = repo_root / "data" / "raw"
    save_index(directory, 2000, "tfidf")


if __name__ == "__main__":
    main()
