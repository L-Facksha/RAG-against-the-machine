from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

from src.api.service import IndexNotFoundError, RagService
from src.models.models import MinimalSource, StudentSearchResults

app = FastAPI(
    title="RAG against the machine",
    description="Local HTTP API for the RAG retrieval and answer pipeline.",
)
rag_service = RagService()


class QueryRequest(BaseModel):
    """Validated request body for search and answer endpoints."""

    query: str = Field(min_length=1)
    k: int = Field(default=5, gt=0)
    retrieval_type: Literal["tfidf", "semantic", "hybrid"] = "tfidf"


class AnswerResponse(BaseModel):
    """Response body containing an answer and its source spans."""

    question: str
    retrieved_sources: list[MinimalSource]
    answer: str


@app.get("/health")
def health() -> dict[str, str]:
    """Return API liveness status."""
    return {"status": "ok"}


@app.post("/search", response_model=StudentSearchResults)
def search(request: QueryRequest) -> StudentSearchResults:
    """Search the index and return retrieved source metadata."""
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")
    try:
        return rag_service.search(
            request.query,
            request.k,
            request.retrieval_type,
        )
    except IndexNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected server error occurred.",
        ) from exc


@app.post("/answer", response_model=AnswerResponse)
def answer(request: QueryRequest) -> AnswerResponse:
    """Generate an answer using retrieval and the existing Qwen pipeline."""
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty.")
    try:

        result = rag_service.answer(
            request.query,
            request.k,
            request.retrieval_type,
        )
        return AnswerResponse.model_validate(result)

    except IndexNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An unexpected server error occurred.",
        ) from exc
