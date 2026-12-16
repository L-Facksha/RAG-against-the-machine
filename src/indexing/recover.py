from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=None)
def _read_source(path: Path) -> str:
    """Read and cache a repository source file as UTF-8 text."""
    repo_root = Path(__file__).resolve().parents[2]
    absolute_path = repo_root / path
    return absolute_path.read_text(encoding="utf-8")


def recover_data(path: Path | str, first_index: int, last_index: int) -> str:
    """Return the inclusive character range from a repository source file."""
    source = _read_source(Path(path))
    return source[first_index:last_index + 1]


def clear_recovery_cache() -> None:
    """Discard cached source-file contents."""
    _read_source.cache_clear()
