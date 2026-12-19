"""Offline tests of the SDK comparison (scripts/compare_pinecone_sdks.py). No network."""

import httpx
import pytest

from scripts.compare_pinecone_sdks import compare_lists, record_requests


def _row(chunk_id: str, score: float) -> dict:
    return {"chunk_id": chunk_id, "score": score, "text_sha256": chunk_id}


def test_score_changes_are_separate_from_ranking_changes() -> None:
    old = [_row("a", 0.9), _row("b", 0.8)]
    same_order = compare_lists(old, [_row("a", 0.9), _row("b", 0.7)])
    assert same_order["same_ranking"] and same_order["scores_changed"] == 1
    assert same_order["max_score_diff"] == pytest.approx(0.1)
    assert not compare_lists(old, [_row("b", 0.8), _row("a", 0.9)])["same_ranking"]


def test_request_over_the_limit_is_never_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []
    # Stands in for the real network layer; monkeypatch restores the original afterwards.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        lambda self, request: sent.append(request) or httpx.Response(200, json={}))
    log = record_requests({"rerank": 1})
    with httpx.Client() as client:
        client.post("https://api.example.test/rerank", json={"query": "q"})
        with pytest.raises(RuntimeError, match="not sent"):
            client.post("https://api.example.test/rerank", json={"query": "q"})
    assert len(sent) == len(log) == 1
