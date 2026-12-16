from pathlib import Path
import joblib
from typing import Any, cast


def load_index() -> dict[str, Any] | None:
    """Load the persisted retrieval index, or report that it is missing."""
    pth = Path('data/processed/index.joblib')
    try:
        loaded = joblib.load(pth)
        if isinstance(loaded, dict):
            return cast(dict[str, Any], loaded)
        return None
    except FileNotFoundError:
        print("ERROR: You should build the vocabulary first (indexing)")
        return None
