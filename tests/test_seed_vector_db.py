"""Tests for scripts/seed_vector_db.py

Imports the seeding functions directly from the script via importlib
(same pattern as test_seed_sqlite.py).

Coverage
--------
- load_static_documents loads all JSON files from a directory
- load_static_documents returns the correct total count (26 docs)
- load_static_documents preserves doc_id and content fields
- load_static_documents stores extra fields as metadata
- load_static_documents raises FileNotFoundError for missing directory
- load_static_documents raises ValueError for missing doc_id
- load_static_documents raises ValueError for missing content
- seed_vector_db upserts the expected number of documents
- seed_vector_db is idempotent (running twice keeps the same total)
- seed_vector_db summary keys are correct
- All known categories are present in the seeded collection
- Semantic search works on the seeded collection (sanity check)
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from parking_chatbot.db.vector_store import get_collection, semantic_search
from parking_chatbot.rag.embeddings import EmbeddingModel

# ── Import seed_vector_db as a module ────────────────────────────────────────

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "seed_vector_db.py"
_spec = importlib.util.spec_from_file_location("seed_vector_db", _SCRIPT)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]

load_static_documents = _mod.load_static_documents
seed_vector_db = _mod.seed_vector_db

# ── Constants ─────────────────────────────────────────────────────────────────

_STATIC_DIR = Path(__file__).resolve().parents[1] / "data" / "static"
_EXPECTED_DOC_COUNT = 27  # 5 hours + 4 general + 7 pricing + 5 location + 6 booking = 27 docs
_EXPECTED_CATEGORIES = {"general", "hours", "pricing", "location", "booking"}
_MODEL_NAME = "all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def embed_model() -> EmbeddingModel:
    return EmbeddingModel(_MODEL_NAME)


# ── load_static_documents ─────────────────────────────────────────────────────


class TestLoadStaticDocuments:
    def test_loads_expected_total_count(self) -> None:
        docs = load_static_documents(_STATIC_DIR)
        assert len(docs) == _EXPECTED_DOC_COUNT

    def test_all_docs_have_non_empty_doc_id(self) -> None:
        docs = load_static_documents(_STATIC_DIR)
        assert all(d.doc_id.strip() != "" for d in docs)

    def test_all_docs_have_non_empty_content(self) -> None:
        docs = load_static_documents(_STATIC_DIR)
        assert all(d.content.strip() != "" for d in docs)

    def test_all_expected_categories_present(self) -> None:
        docs = load_static_documents(_STATIC_DIR)
        categories = {d.metadata.get("category") for d in docs}
        assert _EXPECTED_CATEGORIES.issubset(categories)

    def test_doc_ids_are_unique(self) -> None:
        docs = load_static_documents(_STATIC_DIR)
        ids = [d.doc_id for d in docs]
        assert len(ids) == len(set(ids))

    def test_metadata_contains_title(self) -> None:
        docs = load_static_documents(_STATIC_DIR)
        assert all("title" in d.metadata for d in docs)

    def test_missing_directory_raises_file_not_found(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            load_static_documents(tmp_path / "nonexistent")

    def test_missing_doc_id_raises_value_error(self, tmp_path) -> None:
        bad = [{"content": "some text"}]
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="doc_id"):
            load_static_documents(tmp_path)

    def test_missing_content_raises_value_error(self, tmp_path) -> None:
        bad = [{"doc_id": "x"}]
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="content"):
            load_static_documents(tmp_path)

    def test_empty_directory_returns_empty_list(self, tmp_path) -> None:
        docs = load_static_documents(tmp_path)
        assert docs == []


# ── seed_vector_db ────────────────────────────────────────────────────────────


class TestSeedVectorDb:
    def test_upserts_expected_count(self, tmp_path, embed_model) -> None:
        summary = seed_vector_db(
            static_dir=_STATIC_DIR,
            chroma_dir=tmp_path / "chroma",
            collection_name="test_seed",
            model_name=_MODEL_NAME,
        )
        assert summary["upserted"] == _EXPECTED_DOC_COUNT

    def test_total_matches_loaded(self, tmp_path, embed_model) -> None:
        summary = seed_vector_db(
            static_dir=_STATIC_DIR,
            chroma_dir=tmp_path / "chroma",
            collection_name="test_seed",
            model_name=_MODEL_NAME,
        )
        assert summary["total"] == summary["loaded"]

    def test_summary_has_correct_keys(self, tmp_path, embed_model) -> None:
        summary = seed_vector_db(
            static_dir=_STATIC_DIR,
            chroma_dir=tmp_path / "chroma",
            collection_name="test_seed",
            model_name=_MODEL_NAME,
        )
        assert {"loaded", "upserted", "total"} == set(summary.keys())

    def test_idempotent_second_run(self, tmp_path, embed_model) -> None:
        kwargs = dict(
            static_dir=_STATIC_DIR,
            chroma_dir=tmp_path / "chroma",
            collection_name="test_seed",
            model_name=_MODEL_NAME,
        )
        first = seed_vector_db(**kwargs)
        second = seed_vector_db(**kwargs)
        assert first["total"] == second["total"]

    def test_semantic_search_works_after_seed(self, tmp_path, embed_model) -> None:
        chroma_dir = tmp_path / "chroma"
        seed_vector_db(
            static_dir=_STATIC_DIR,
            chroma_dir=chroma_dir,
            collection_name="test_seed",
            model_name=_MODEL_NAME,
        )
        col = get_collection(persist_dir=chroma_dir, collection_name="test_seed")
        results = semantic_search(col, "what are the opening hours?", embed_model, top_k=3)
        assert len(results) == 3
        # At least one result should be from the 'hours' category
        categories = {r.metadata.get("category") for r in results}
        assert "hours" in categories
