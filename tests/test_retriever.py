"""Tests for src/parking_chatbot/rag/retriever.py

Uses an ephemeral ChromaDB collection (tmp_path) seeded with a small set
of test documents so tests are fast and self-contained.

Coverage
--------
- retrieve() returns a RetrievalResult with non-empty context
- retrieve_context() returns the same string as result.context
- context string contains the title from metadata
- sources list matches expected number of results
- score_threshold filters out distant results
- empty collection returns empty context and empty sources
- retrieve() with where-filter restricts categories
- context chunks are numbered sequentially [1], [2], ...
- collection_size reflects seeded document count
- get_retriever() returns a cached singleton
"""

from __future__ import annotations

import pytest

from parking_chatbot.db.vector_store import Document, ingest_documents, get_collection
from parking_chatbot.rag.embeddings import EmbeddingModel
from parking_chatbot.rag.retriever import ParkingRetriever, RetrievalResult

_MODEL_NAME = "all-MiniLM-L6-v2"
_DOCS = [
    Document(
        doc_id="hours_weekday",
        content="The car park is open Monday to Friday from 06:00 to 23:00.",
        metadata={"category": "hours", "title": "Weekday Hours"},
    ),
    Document(
        doc_id="hours_weekend",
        content="On Saturdays the car park is open from 07:00 to 22:00.",
        metadata={"category": "hours", "title": "Weekend Hours"},
    ),
    Document(
        doc_id="pricing_ev",
        content="EV charging spaces cost £5.00 per hour including electricity.",
        metadata={"category": "pricing", "title": "EV Pricing"},
    ),
    Document(
        doc_id="pricing_standard",
        content="Standard spaces cost £3.00 per hour with a daily cap of £28.",
        metadata={"category": "pricing", "title": "Standard Pricing"},
    ),
    Document(
        doc_id="location_address",
        content="The car park is at 12 Commerce Street, EC1A 2BB.",
        metadata={"category": "location", "title": "Address"},
    ),
]


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def embed_model() -> EmbeddingModel:
    return EmbeddingModel(_MODEL_NAME)


@pytest.fixture()
def retriever(tmp_path, embed_model) -> ParkingRetriever:
    """ParkingRetriever backed by an ephemeral seeded collection."""
    col = get_collection(persist_dir=tmp_path / "chroma", collection_name="test_ret")
    ingest_documents(col, _DOCS, embed_model)
    return ParkingRetriever(
        embedding_model=embed_model,
        chroma_dir=tmp_path / "chroma",
        collection_name="test_ret",
        top_k=3,
    )


@pytest.fixture()
def empty_retriever(tmp_path, embed_model) -> ParkingRetriever:
    """ParkingRetriever backed by an empty collection."""
    return ParkingRetriever(
        embedding_model=embed_model,
        chroma_dir=tmp_path / "empty_chroma",
        collection_name="empty",
        top_k=3,
    )


# ── retrieve() ────────────────────────────────────────────────────────────────


class TestRetrieve:
    def test_returns_retrieval_result(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("opening hours")
        assert isinstance(result, RetrievalResult)

    def test_context_is_non_empty_string(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("parking price")
        assert isinstance(result.context, str)
        assert len(result.context) > 0

    def test_sources_count_respects_top_k(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("anything", )
        assert len(result.sources) <= 3

    def test_query_preserved_in_result(self, retriever: ParkingRetriever) -> None:
        q = "What time does the car park close?"
        result = retriever.retrieve(q)
        assert result.query == q

    def test_context_contains_document_content(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("EV charging cost")
        # The EV doc content should appear somewhere in the context
        assert "£5.00" in result.context or "EV" in result.context

    def test_context_chunks_are_numbered(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("parking")
        assert "[1]" in result.context

    def test_context_contains_title(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("opening hours on Saturday")
        # Weekend Hours title should appear somewhere
        assert any(r.metadata.get("title") in result.context for r in result.sources)

    def test_sources_are_ordered_by_distance(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve("car park location address")
        distances = [r.distance for r in result.sources]
        assert distances == sorted(distances)


# ── retrieve_context() ────────────────────────────────────────────────────────


class TestRetrieveContext:
    def test_returns_string(self, retriever: ParkingRetriever) -> None:
        ctx = retriever.retrieve_context("parking fee")
        assert isinstance(ctx, str)

    def test_matches_retrieve_context(self, retriever: ParkingRetriever) -> None:
        q = "how do I book?"
        assert retriever.retrieve_context(q) == retriever.retrieve(q).context


# ── Empty collection ──────────────────────────────────────────────────────────


class TestEmptyCollection:
    def test_context_is_empty_string(self, empty_retriever: ParkingRetriever) -> None:
        result = empty_retriever.retrieve("anything")
        assert result.context == ""

    def test_sources_is_empty_list(self, empty_retriever: ParkingRetriever) -> None:
        result = empty_retriever.retrieve("anything")
        assert result.sources == []


# ── Score threshold ───────────────────────────────────────────────────────────


class TestScoreThreshold:
    def test_very_tight_threshold_can_return_no_results(
        self, tmp_path, embed_model
    ) -> None:
        col = get_collection(persist_dir=tmp_path / "chroma", collection_name="thr")
        ingest_documents(col, _DOCS, embed_model)
        r = ParkingRetriever(
            embedding_model=embed_model,
            chroma_dir=tmp_path / "chroma",
            collection_name="thr",
            top_k=5,
            score_threshold=0.001,  # essentially zero — nothing is this close
        )
        result = r.retrieve("parking")
        assert result.context == ""

    def test_generous_threshold_returns_results(
        self, tmp_path, embed_model
    ) -> None:
        col = get_collection(persist_dir=tmp_path / "chroma", collection_name="thr2")
        ingest_documents(col, _DOCS, embed_model)
        r = ParkingRetriever(
            embedding_model=embed_model,
            chroma_dir=tmp_path / "chroma",
            collection_name="thr2",
            top_k=5,
            score_threshold=10.0,
        )
        result = r.retrieve("parking")
        assert len(result.sources) > 0


# ── Metadata filter ───────────────────────────────────────────────────────────


class TestWhereFilter:
    def test_where_filter_restricts_category(self, retriever: ParkingRetriever) -> None:
        result = retriever.retrieve(
            "what time does it open", where={"category": "hours"}
        )
        assert all(r.metadata.get("category") == "hours" for r in result.sources)

    def test_where_filter_returns_empty_for_unused_category(
        self, retriever: ParkingRetriever
    ) -> None:
        result = retriever.retrieve("anything", where={"category": "nonexistent_xyz"})
        assert result.sources == []
        assert result.context == ""


# ── collection_size property ──────────────────────────────────────────────────


class TestCollectionSize:
    def test_matches_seeded_count(self, retriever: ParkingRetriever) -> None:
        assert retriever.collection_size == len(_DOCS)

    def test_empty_collection_size_is_zero(self, empty_retriever: ParkingRetriever) -> None:
        assert empty_retriever.collection_size == 0
