"""Tests for the FastAPI routes (Step 11 POST /api/query, plus / and /health).

TestClient sends requests to the app in-process (no server, no network).
`app.dependency_overrides` swaps the real answer function for a fake one,
so no retrieval or LLM call is ever made.
"""

import pytest
# TestClient: calls the FastAPI app like an HTTP client would, in memory.
from fastapi.testclient import TestClient

from app.api.routes import get_answer_fn
from app.embeddings.openrouter import EmbeddingError
from app.generation.llm import GenerationError
from app.generation.models import Latency, RAGAnswer, SourceReference, TokenUsage
from app.generation.pipeline import MAX_QUESTION_CHARS
from app.main import app
from app.vectorstore.pinecone_store import VectorStoreError

SECRET = "sk-or-SECRET-should-never-leak"


def _answer(question: str) -> RAGAnswer:
    source = SourceReference(source_id=1, chunk_id="nist-sp-800-53-r5-p46-s0", document="nist-sp-800-53-r5.pdf",
                             document_title="NIST SP 800-53 Rev. 5 Security and Privacy Controls", page_number=46,
                             control_id="AC-2", control_title="ACCOUNT MANAGEMENT", rerank_rank=1, rerank_score=0.9)
    return RAGAnswer(question=question, answer="Define account types [1].", abstained=False, citations=[source],
                     retrieved_evidence=[source], generation_model="google/gemini-3.1-flash-lite",
                     retrieval_method="reranked", evidence_count=1, finish_reason="stop",
                     usage=TokenUsage(input_tokens=900, output_tokens=30, total_tokens=930),
                     latency=Latency(retrieval_ms=7000, generation_ms=900, total_ms=7900))


# A fixture with `yield`: code before yield is setup, code after is cleanup.
@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    # Remove any fake dependency so other tests see the real app.
    app.dependency_overrides.clear()


def _use(answer_fn) -> list[str]:
    """Make the endpoint call `answer_fn`; returns the list of questions it received."""
    received: list[str] = []

    def wrapped(question: str) -> RAGAnswer:
        received.append(question)
        return answer_fn(question)

    # The endpoint asks FastAPI for get_answer_fn(); the override answers instead.
    app.dependency_overrides[get_answer_fn] = lambda: wrapped
    return received


def test_root_and_health_still_work(client: TestClient) -> None:
    assert client.get("/").json() == {"message": "SecurityDocs RAG API is running"}
    assert client.get("/health").json() == {"status": "healthy"}


def test_valid_question_returns_answer_and_structured_citations(client: TestClient) -> None:
    received = _use(_answer)
    response = client.post("/api/query", json={"question": "  What is AC-2 Account Management?  "})

    assert response.status_code == 200
    body = response.json()
    assert received == ["What is AC-2 Account Management?"]  # stripped before answering
    assert body["answer"] == "Define account types [1]."
    citation = body["citations"][0]
    assert (citation["source_id"], citation["document"], citation["page_number"], citation["control_id"]) == (
        1, "nist-sp-800-53-r5.pdf", 46, "AC-2")
    assert body["generation_model"] == "google/gemini-3.1-flash-lite"
    assert body["evidence_count"] == 1
    assert body["usage"]["total_tokens"] == 930
    assert body["latency"]["total_ms"] == 7900


@pytest.mark.parametrize("payload", [{}, {"question": None}, {"question": 5}, {"text": "What is AC-2?"}])
def test_malformed_request_is_422(client: TestClient, payload: dict) -> None:
    received = _use(_answer)
    assert client.post("/api/query", json=payload).status_code == 422
    assert received == []


@pytest.mark.parametrize("question", ["", "    ", "x" * (MAX_QUESTION_CHARS + 1)])
def test_empty_or_too_long_question_is_422_without_answering(client: TestClient, question: str) -> None:
    received = _use(_answer)
    response = client.post("/api/query", json={"question": question})
    assert response.status_code == 422
    assert received == []


@pytest.mark.parametrize("kind, status", [
    ("timeout", 504), ("rate_limited", 503), ("unavailable", 503),
    ("provider_error", 502), ("invalid_response", 502),
])
def test_generation_failures_become_controlled_errors(client: TestClient, kind: str, status: int) -> None:
    def failing(question: str) -> RAGAnswer:
        raise GenerationError(f"OpenRouter returned HTTP 500: upstream said {SECRET}", kind)

    _use(failing)
    response = client.post("/api/query", json={"question": "What is AC-2?"})
    assert response.status_code == status
    # Generic message only: no provider details, secrets or stack traces.
    assert SECRET not in response.text
    assert "Traceback" not in response.text
    assert "answer generation" in response.json()["detail"]


@pytest.mark.parametrize("error", [EmbeddingError(f"bad key {SECRET}"), VectorStoreError("pinecone down"),
                                   FileNotFoundError("data/raw")])
def test_retrieval_failures_become_503(client: TestClient, error: Exception) -> None:
    def failing(question: str) -> RAGAnswer:
        raise error

    _use(failing)
    response = client.post("/api/query", json={"question": "What is AC-2?"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Document retrieval is currently unavailable."}


def test_unexpected_error_is_500_without_details(client: TestClient) -> None:
    def failing(question: str) -> RAGAnswer:
        raise RuntimeError(f"something broke with {SECRET}")

    _use(failing)
    response = client.post("/api/query", json={"question": "What is AC-2?"})
    assert response.status_code == 500
    assert SECRET not in response.text and "Traceback" not in response.text


def test_get_is_not_allowed(client: TestClient) -> None:
    assert client.get("/api/query").status_code == 405
