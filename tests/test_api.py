from fastapi.testclient import TestClient
import pytest
from typing import Any

from src.api.app import app, rag_service
from src.api.service import IndexNotFoundError
from src.models.models import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
)


@pytest.fixture
def client() -> Any:
    with TestClient(app) as test_client:
        yield test_client


def search_result(query: str, k: int) -> StudentSearchResults:
    return StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="query",
                question=query,
                retrieved_sources=[
                    MinimalSource(
                        file_path="data/raw/example.md",
                        first_character_index=0,
                        last_character_index=199,
                    )
                ],
            )
        ],
        k=k,
    )


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    "retrieval_type",
    ["tfidf", "semantic", "hybrid"],
)
def test_successful_search(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_type: str,
) -> None:
    def fake_search(query: str, k: int, requested_type: str
                    ) -> StudentSearchResults:
        assert requested_type == retrieval_type
        return search_result(query, k)

    monkeypatch.setattr(rag_service, "search", fake_search)
    response = client.post(
        "/search",
        json={
            "query": "How does the scheduler work?",
            "k": 5,
            "retrieval_type": retrieval_type,
        },
    )

    assert response.status_code == 200
    assert response.json()["search_results"][0]["question"] == (
        "How does the scheduler work?"
    )


def test_successful_answer(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        rag_service,
        "answer",
        lambda query, k, retrieval_type: {
            "question": query,
            "retrieved_sources": [
                {
                    "file_path": "data/raw/example.md",
                    "first_character_index": 0,
                    "last_character_index": 199,
                }
            ],
            "answer": "The scheduler uses a queue.",
        },
    )
    response = client.post(
        "/answer",
        json={
            "query": "How does the scheduler work?",
            "k": 5,
            "retrieval_type": "hybrid",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "The scheduler uses a queue."


@pytest.mark.parametrize(
    ("payload", "status_code"),
    [
        ({"query": "", "k": 5, "retrieval_type": "tfidf"}, 422),
        (
            {"query": "test", "k": 5, "retrieval_type": "unknown"},
            422,
        ),
        ({"query": "test", "k": 0, "retrieval_type": "tfidf"}, 422),
    ],
)
def test_invalid_request(
    client: TestClient,
    payload: dict[str, object],
    status_code: int,
) -> None:
    response = client.post("/search", json=payload)
    assert response.status_code == status_code


def test_missing_index(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_index(*args: object, **kwargs: object) -> None:
        raise IndexNotFoundError("Index was not found.")

    monkeypatch.setattr(rag_service, "search", missing_index)
    response = client.post(
        "/search",
        json={"query": "test", "k": 5, "retrieval_type": "tfidf"},
    )

    assert response.status_code == 404
    assert "Index" in response.json()["detail"]


def test_api_error_handling(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_search(*args: object, **kwargs: object) -> None:
        raise RuntimeError("sensitive internal details")

    monkeypatch.setattr(rag_service, "search", broken_search)
    response = client.post(
        "/search",
        json={"query": "test", "k": 5, "retrieval_type": "tfidf"},
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "An unexpected server error occurred."
    }
