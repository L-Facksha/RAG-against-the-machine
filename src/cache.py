from diskcache import Cache
import hashlib
from pathlib import Path
from typing import cast

cache = Cache("data/processed/answer_cache")


def get_cached_answer(key: str) -> object | None:
    """Return the cached value for a key, or ``None`` if it is absent."""
    return cast(object | None, cache.get(key))


def save_cached_answer(key: str, result: object) -> None:
    """Store a result in the persistent answer cache."""
    cache.set(key, result)


def generate_cache_key(
    query: str,
    k: int,
    retrieval_type: str,
) -> str:
    """Create a stable cache key for one query and retrieval configuration."""
    key = f"{query}|{k}|{retrieval_type}"
    return hashlib.sha256(key.encode()).hexdigest()


def generate_answer_dataset_cache_key(
    student_search_results_path: str,
    save_directory: str,
) -> str:
    """Create a cache key from search-result contents and output location."""
    path = (Path.cwd() / student_search_results_path).resolve()
    content_hashes = hashlib.sha256(path.read_bytes()).hexdigest()
    key = f"answer_dataset|{content_hashes}|{save_directory}"
    return hashlib.sha256(key.encode()).hexdigest()


def generate_search_dataset_cache_key(
    dataset_path: str,
    k: int,
    save_directory: str,
    retrieval_type: str,
    lexical_weight: float,
    semantic_weight: float,
) -> str:
    """Create a cache key from dataset contents and retrieval settings."""
    path = (Path.cwd() / dataset_path).resolve()
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    key = (
        f"search_dataset|{content_hash}|{k}|{save_directory}|"
        f"{retrieval_type}|{lexical_weight}|{semantic_weight}"
    )
    return hashlib.sha256(key.encode()).hexdigest()
