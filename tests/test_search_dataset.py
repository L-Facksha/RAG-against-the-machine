import json
from pathlib import Path
import pytest

import numpy as np
from scipy.sparse import csr_matrix

from src.chunking.chuncker import Chunk
from src.indexing.embeddings import DEFAULT_EMBEDDING_MODEL
from src.retrieval.search_dataset import search_dataset


class FakeVectorizer:

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def transform(self, texts: list[str]) -> csr_matrix:
        self.calls.append(texts)
        return csr_matrix([[1.0, 0.0], [0.0, 1.0]])


def _questions_file(tmp_path: Path) -> str:
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            {
                "rag_questions": [
                    {"question_id": "q1", "question": "alpha"},
                    {"question_id": "q2", "question": "beta"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            file_path="data/raw/a.py",
            first_character_index=0,
            last_character_index=9,
        ),
        Chunk(
            file_path="data/raw/b.py",
            first_character_index=10,
            last_character_index=19,
        ),
        Chunk(
            file_path="data/raw/c.py",
            first_character_index=20,
            last_character_index=29,
        ),
    ]


def test_tfidf_dataset_search_batches_vectorization_and_preserves_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    vectorizer = FakeVectorizer()
    monkeypatch.setattr(
        "src.retrieval.search_dataset.load_index",
        lambda: {
            "tf_idf": csr_matrix(
                [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
            ),
            "vectorizer": vectorizer,
            "chunks": _chunks(),
            "embedding": None,
        },
    )
    monkeypatch.setattr(
        "src.retrieval.search_dataset.expand_identifiers",
        lambda text: text,
    )

    result = search_dataset(
        _questions_file(tmp_path),
        1,
        str(tmp_path / "output"),
        "tfidf",
    )

    assert result is not None
    assert len(vectorizer.calls) == 1
    assert vectorizer.calls[0] == ["alpha", "beta"]
    output = json.loads(
        (tmp_path / "output" / "questions.json").read_text(
            encoding="utf-8"
        )
    )
    assert output == result.model_dump()
    assert [entry["question_id"] for entry in output["search_results"]] == [
        "q1",
        "q2",
    ]
    assert [
        entry["retrieved_sources"][0]["file_path"]
        for entry in output["search_results"]
    ] == ["data/raw/a.py", "data/raw/b.py"]


def test_semantic_dataset_search_batches_embeddings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []

    def fake_embed_queries(questions: list[str]) -> np.ndarray:
        calls.append(questions)
        return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(
        "src.retrieval.search_dataset.load_index",
        lambda: {
            "tf_idf": None,
            "vectorizer": None,
            "chunks": _chunks(),
            "embedding": np.array(
                [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                dtype=np.float32,
            ),
            "embedding_model": DEFAULT_EMBEDDING_MODEL,
        },
    )
    monkeypatch.setattr(
        "src.retrieval.search_dataset.embed_queries",
        fake_embed_queries,
    )

    result = search_dataset(
        _questions_file(tmp_path),
        1,
        str(tmp_path / "semantic-output"),
        "semantic",
    )

    assert result is not None
    assert calls == [["alpha", "beta"]]
    assert [
        entry.retrieved_sources[0].file_path
        for entry in result.search_results
    ] == ["data/raw/a.py", "data/raw/b.py"]
