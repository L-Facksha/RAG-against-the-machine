from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=None)
def _read_source(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[2]
    absolute_path = repo_root / path
    return absolute_path.read_text(encoding="utf-8")


def recover_data(path: Path, first_index: int, last_index: int) -> str:
    source = _read_source(path)
    return source[first_index:last_index + 1]


def clear_recovery_cache() -> None:
    _read_source.cache_clear()
