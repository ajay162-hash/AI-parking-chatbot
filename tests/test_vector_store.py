"""Tests for src/parking_chatbot/db/vector_store.py

Uses a real (ephemeral) ChromaDB PersistentClient in tmp_path so tests
never touch the project's data/chroma/ directory.

Coverage
--------
- get_collection creates a fresh collection with count 0
- ingest_documents inserts the expected number of docs
- ingest_documents is idempotent (upsert semantics)
- semantic_search returns SearchResult objects in ranked order
- semantic_search respects top_k
- semantic_search returns empty list on empty collection
- semantic_search with metadata `where` filter restricts results
- Relevant query returns a more related document first
- Distance values are non-negative floats
- Document metadata is round-tripped correctly
"""

from __future__ import annotations

import pytest

from parking_chatbot.db.vector_store import (
    Document,
    SearchResult,
    get_collection,
    ingest_documents,
    semantic_search,
)
from parking_chatbot.rag.embeddings import EmbeddingModel

# ── Module-level model (shared, loaded once) ──────────────────────────────────

_MODEL_NAME = "all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def embed_model() -> EmbeddingModel:
    return EmbeddingModel(_MODEL_NAME)


# ── Sample documents ──────────────────────────────────────────────────────────

_SAMPLE_DOCS = [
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
        content="EV charging spaces are charged at £5.00 per hour including electricity.",
        metadata={"category": "pricing", "title": "EV Pricing"},
    ),
    Document(
        doc_id="pricing_standard",
        content="Standard spaces cost £3.00 per hour with a daily cap of £28.",
        metadata={"category": "pricing", "title": "Standard Pricing"},
    ),
    Document(
        doc_id="location_address",
        content="The car park is located at 12 Commerce Street, EC1A 2BB.",
        metadata={"category": "location", "title": "Address"},
    ),
]


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def empty_collection(tmp_path):
    """Empty ChromaDB collection backed by a temp directory."""
    return get_collection(persist_dir=tmp_path / "chroma", collection_name="test_parking")


@pytest.fixture()
def seeded_collection(tmp_path, embed_model):
    """Collection pre-loaded with SAMPLE_DOCS."""
    col = get_collection(persist_dir=tmp_path / "chroma", collection_name="test_parking")
    ingest_documents(col, _SAMPLE_DOCS, embed_model)
    return col


# ── Collection creation ───────────────────────────────────────────────────────


class TestGetCollection:
    def test_empty_on_creation(self, empty_collection) -> None:
        assert empty_collection.count() == 0

    def test_same_name_returns_same_collection(self, tmp_path) -> None:
        col1 = get_collection(persist_dir=tmp_path / "chroma", collection_name="test_col")
        col2 = get_collection(persist_dir=tmp_path / "chroma", collection_name="test_col")
        assert col1.name == col2.name


# ── Ingestion ─────────────────────────────────────────────────────────────────


class TestIngestDocuments:
    def test_inserts_expected_count(self, empty_collection, embed_model) -> None:
        summary = ingest_documents(empty_collection, _SAMPLE_DOCS, embed_model)
        assert summary["upserted"] == len(_SAMPLE_DOCS)

    def test_total_matches_collection_count(self, empty_collection, embed_model) -> None:
        summary = ingest_documents(empty_collection, _SAMPLE_DOCS, embed_model)
        assert summary["total"] == empty_collection.count()

    def test_idempotent_reingest_does_not_duplicate(self, empty_collection, embed_model) -> None:
        ingest_documents(empty_collection, _SAMPLE_DOCS, embed_model)
        ingest_documents(empty_collection, _SAMPLE_DOCS, embed_model)
        assert empty_collection.count() == len(_SAMPLE_DOCS)

    def test_empty_document_list_returns_zero_upserted(self, empty_collection, embed_model) -> None:
        summary = ingest_documents(empty_collection, [], embed_model)
        assert summary["upserted"] == 0

    def test_metadata_stored_correctly(self, empty_collection, embed_model) -> None:
        ingest_documents(empty_collection, [_SAMPLE_DOCS[0]], embed_model)
        result = empty_collection.get(ids=["hours_weekday"], include=["metadatas"])
        assert result["metadatas"][0]["category"] == "hours"


# ── Search ────────────────────────────────────────────────────────────────────


class TestSemanticSearch:
    def test_returns_search_result_objects(self, seeded_collection, embed_model) -> None:
        results = semantic_search(seeded_collection, "opening times", embed_model, top_k=2)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_respects_top_k(self, seeded_collection, embed_model) -> None:
        results = semantic_search(seeded_collection, "parking cost", embed_model, top_k=2)
        assert len(results) <= 2

    def test_returns_all_when_top_k_exceeds_collection_size(
        self, seeded_collection, embed_model
    ) -> None:
        results = semantic_search(seeded_collection, "parking", embed_model, top_k=100)
        assert len(results) == len(_SAMPLE_DOCS)

    def test_empty_collection_returns_empty_list(self, empty_collection, embed_model) -> None:
        results = semantic_search(empty_collection, "anything", embed_model)
        assert results == []

    def test_distances_are_non_negative(self, seeded_collection, embed_model) -> None:
        results = semantic_search(seeded_collection, "hours", embed_model, top_k=3)
        assert all(r.distance >= 0.0 for r in results)

    def test_ordered_by_ascending_distance(self, seeded_collection, embed_model) -> None:
        results = semantic_search(seeded_collection, "EV charging price", embed_model, top_k=5)
        distances = [r.distance for r in results]
        assert distances == sorted(distances)

    def test_relevant_document_ranks_first(self, seeded_collection, embed_model) -> None:
        """Querying about EV charging should surface the EV pricing doc first."""
        results = semantic_search(
            seeded_collection, "how much does EV charging cost?", embed_model, top_k=5
        )
        assert results[0].doc_id == "pricing_ev"

    def test_where_filter_restricts_category(self, seeded_collection, embed_model) -> None:
        results = semantic_search(
            seeded_collection,
            "what time does it open?",
            embed_model,
            top_k=5,
            where={"category": "hours"},
        )
        assert all(r.metadata.get("category") == "hours" for r in results)

    def test_result_content_is_non_empty_string(self, seeded_collection, embed_model) -> None:
        results = semantic_search(seeded_collection, "parking location", embed_model, top_k=1)
        assert isinstance(results[0].content, str)
        assert len(results[0].content) > 0
