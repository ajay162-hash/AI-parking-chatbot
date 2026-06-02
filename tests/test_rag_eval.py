"""Tests for evaluation/rag_eval.py.

All ChromaDB and embedding calls are mocked so tests run without the live
vector store.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from parking_chatbot.db.vector_store import SearchResult
from parking_chatbot.evaluation.rag_eval import (
    EvalReport,
    QueryResult,
    _is_relevant,
    _precision_at_k,
    _recall_at_k,
    _reciprocal_rank,
    print_report,
    run_evaluation,
)


# ---------------------------------------------------------------------------
# Unit tests for metric helpers
# ---------------------------------------------------------------------------


def test_is_relevant_by_category():
    assert _is_relevant("doc1", "hours", ["hours"], []) is True


def test_is_relevant_by_doc_id():
    assert _is_relevant("hours_weekday", "other", ["hours"], ["hours_weekday"]) is True


def test_is_relevant_false():
    assert _is_relevant("noise_doc", "location", ["pricing"], []) is False


def test_precision_at_k_all_relevant():
    retrieved = [{"doc_id": "a", "category": "hours"}, {"doc_id": "b", "category": "hours"}]
    assert _precision_at_k(retrieved, ["hours"], []) == 1.0


def test_precision_at_k_half_relevant():
    retrieved = [{"doc_id": "a", "category": "hours"}, {"doc_id": "b", "category": "pricing"}]
    assert _precision_at_k(retrieved, ["hours"], []) == 0.5


def test_precision_at_k_empty():
    assert _precision_at_k([], ["hours"], []) == 0.0


def test_recall_at_k_all_categories_hit():
    retrieved = [{"doc_id": "a", "category": "hours"}, {"doc_id": "b", "category": "booking"}]
    assert _recall_at_k(retrieved, [], ["hours", "booking"]) == 1.0


def test_recall_at_k_partial():
    retrieved = [{"doc_id": "a", "category": "hours"}]
    assert _recall_at_k(retrieved, [], ["hours", "booking"]) == 0.5


def test_recall_at_k_no_relevant_categories():
    assert _recall_at_k([], [], []) == 1.0


def test_reciprocal_rank_first_hit():
    retrieved = [{"doc_id": "a", "category": "hours"}, {"doc_id": "b", "category": "pricing"}]
    assert _reciprocal_rank(retrieved, ["hours"], []) == 1.0


def test_reciprocal_rank_second_hit():
    retrieved = [{"doc_id": "a", "category": "noise"}, {"doc_id": "b", "category": "hours"}]
    assert _reciprocal_rank(retrieved, ["hours"], []) == pytest.approx(0.5)


def test_reciprocal_rank_no_hit():
    retrieved = [{"doc_id": "a", "category": "noise"}]
    assert _reciprocal_rank(retrieved, ["hours"], []) == 0.0


# ---------------------------------------------------------------------------
# run_evaluation (mocked ChromaDB)
# ---------------------------------------------------------------------------


def _make_search_result(doc_id: str, category: str, distance: float = 0.4) -> SearchResult:
    return SearchResult(
        doc_id=doc_id,
        content=f"Content for {doc_id}",
        metadata={"category": category, "title": doc_id},
        distance=distance,
    )


@pytest.fixture()
def mock_semantic_search():
    """Patch semantic_search to return one relevant result per query."""

    def _side_effect(collection, query, embed_model, top_k=5):
        # Return a result with a category that matches the query's relevant_categories
        from parking_chatbot.evaluation.rag_eval import EVAL_QUERIES

        for eq in EVAL_QUERIES:
            if eq["query"] == query:
                cat = eq["relevant_categories"][0]
                # Use the correct category name from actual data
                return [_make_search_result(f"{cat}_mock", cat, 0.4)]
        return []

    with patch("parking_chatbot.evaluation.rag_eval.semantic_search", side_effect=_side_effect):
        yield


@pytest.fixture()
def mock_collection():
    with patch("parking_chatbot.evaluation.rag_eval.get_collection", return_value=MagicMock()):
        yield


@pytest.fixture()
def mock_embed_model():
    with patch("parking_chatbot.evaluation.rag_eval.get_embedding_model", return_value=MagicMock()):
        yield


def test_run_evaluation_returns_report(mock_semantic_search, mock_collection, mock_embed_model, tmp_path):
    report = run_evaluation(k=5, output_path=tmp_path / "report.json")

    assert isinstance(report, EvalReport)
    assert report.num_queries == len(report.query_results)
    assert 0.0 <= report.mean_precision <= 1.0
    assert 0.0 <= report.mean_recall <= 1.0
    assert 0.0 <= report.mrr <= 1.0
    assert report.mean_latency_ms >= 0.0


def test_run_evaluation_saves_json(mock_semantic_search, mock_collection, mock_embed_model, tmp_path):
    out = tmp_path / "report.json"
    run_evaluation(k=3, output_path=out)

    assert out.exists()
    data = json.loads(out.read_text())
    assert "mean_precision" in data
    assert "query_results" in data


def test_run_evaluation_all_relevant(mock_semantic_search, mock_collection, mock_embed_model, tmp_path):
    """With mocked results returning the first relevant category, recall >= 0.5."""
    report = run_evaluation(k=5, output_path=tmp_path / "r.json")
    for qr in report.query_results:
        assert qr.recall_at_k >= 0.5, f"Expected recall>=0.5 for: {qr.query}"


def test_run_evaluation_score_threshold_filters(mock_collection, mock_embed_model, tmp_path):
    """A threshold of 0.0 should exclude all results → recall=0."""

    def _all_far(collection, query, embed_model, top_k=5):
        return [_make_search_result("far_doc", "noise", distance=0.9)]

    with patch("parking_chatbot.evaluation.rag_eval.semantic_search", side_effect=_all_far):
        report = run_evaluation(k=5, score_threshold=0.0, output_path=tmp_path / "r.json")

    # After filtering at threshold=0.0, all retrieved docs are removed
    for qr in report.query_results:
        assert qr.retrieved_doc_ids == []


# ---------------------------------------------------------------------------
# print_report (smoke test — no assertions on content, just no crash)
# ---------------------------------------------------------------------------


def test_print_report_does_not_crash(capsys):
    qr = QueryResult(
        query="Test query?",
        k=5,
        relevant_categories=["hours"],
        relevant_doc_ids=[],
        retrieved_doc_ids=["hours_weekday"],
        retrieved_categories=["hours"],
        distances=[0.43],
        latency_ms=12.5,
        precision_at_k=1.0,
        recall_at_k=1.0,
        reciprocal_rank=1.0,
    )
    report = EvalReport(
        k=5,
        num_queries=1,
        mean_precision=1.0,
        mean_recall=1.0,
        mrr=1.0,
        mean_latency_ms=12.5,
        p95_latency_ms=12.5,
        query_results=[qr],
    )
    print_report(report)
    captured = capsys.readouterr()
    assert "RAG Evaluation Report" in captured.out
    assert "Test query?" in captured.out
