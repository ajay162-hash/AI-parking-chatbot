"""Tests for src/parking_chatbot/rag/embeddings.py

These tests actually load the sentence-transformers model (all-MiniLM-L6-v2).
The first run will download ~80 MB — expected and normal.

Coverage
--------
- EmbeddingModel.embed_query returns a list[float] of the correct dimension
- EmbeddingModel.embed_texts returns one vector per text
- Different texts produce different embedding vectors
- Identical texts produce identical (or near-identical) embedding vectors
- ValueError raised for empty input to embed_texts
- EmbeddingModel.dimension matches the vector length
- EmbeddingModel.model_name is preserved
- get_embedding_model() returns a cached singleton (same object both calls)
- get_embedding_model(name) override is respected
- EmbeddingModel stores floats (not numpy arrays)
"""

from __future__ import annotations

import math

import pytest

from parking_chatbot.rag.embeddings import EmbeddingModel, get_embedding_model

# ── Shared fixture — loads the model once per module ─────────────────────────

_MODEL_NAME = "all-MiniLM-L6-v2"
_EXPECTED_DIM = 384  # known dimension for all-MiniLM-L6-v2


@pytest.fixture(scope="module")
def model() -> EmbeddingModel:
    """Return a real EmbeddingModel for all-MiniLM-L6-v2."""
    return EmbeddingModel(_MODEL_NAME)


# ── Basic query embedding ─────────────────────────────────────────────────────


class TestEmbedQuery:
    def test_returns_list_of_floats(self, model: EmbeddingModel) -> None:
        vec = model.embed_query("Where can I park near the city centre?")
        assert isinstance(vec, list)
        assert all(isinstance(x, float) for x in vec)

    def test_correct_dimension(self, model: EmbeddingModel) -> None:
        vec = model.embed_query("parking availability")
        assert len(vec) == _EXPECTED_DIM

    def test_vector_is_not_all_zeros(self, model: EmbeddingModel) -> None:
        vec = model.embed_query("EV charging spaces")
        assert any(x != 0.0 for x in vec)


# ── Batch text embedding ──────────────────────────────────────────────────────


class TestEmbedTexts:
    def test_single_text_returns_one_vector(self, model: EmbeddingModel) -> None:
        vecs = model.embed_texts(["parking fee"])
        assert len(vecs) == 1
        assert len(vecs[0]) == _EXPECTED_DIM

    def test_multiple_texts_return_correct_count(self, model: EmbeddingModel) -> None:
        texts = ["disabled parking", "EV charging cost", "opening hours", "how to cancel"]
        vecs = model.embed_texts(texts)
        assert len(vecs) == len(texts)

    def test_each_vector_has_correct_dimension(self, model: EmbeddingModel) -> None:
        vecs = model.embed_texts(["a", "b", "c"])
        assert all(len(v) == _EXPECTED_DIM for v in vecs)

    def test_empty_input_raises_value_error(self, model: EmbeddingModel) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            model.embed_texts([])


# ── Semantic correctness ──────────────────────────────────────────────────────


class TestSemanticProperties:
    def test_different_texts_produce_different_vectors(self, model: EmbeddingModel) -> None:
        v1 = model.embed_query("What are the opening hours?")
        v2 = model.embed_query("How do I charge my electric car?")
        # Vectors must not be element-wise identical
        assert v1 != v2

    def test_identical_texts_produce_identical_vectors(self, model: EmbeddingModel) -> None:
        text = "City Centre Parking Hub is open Monday to Friday."
        v1 = model.embed_query(text)
        v2 = model.embed_query(text)
        assert v1 == v2

    def test_similar_texts_have_higher_cosine_similarity(self, model: EmbeddingModel) -> None:
        """Semantically related queries should be closer than unrelated ones."""
        def cosine(a: list[float], b: list[float]) -> float:
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x ** 2 for x in a))
            norm_b = math.sqrt(sum(x ** 2 for x in b))
            return dot / (norm_a * norm_b)

        v_parking = model.embed_query("parking space availability")
        v_spaces = model.embed_query("available car park slots")
        v_food = model.embed_query("best pizza restaurant nearby")

        sim_related = cosine(v_parking, v_spaces)
        sim_unrelated = cosine(v_parking, v_food)
        assert sim_related > sim_unrelated


# ── Model properties ──────────────────────────────────────────────────────────


class TestModelProperties:
    def test_dimension_property_matches_vector_length(self, model: EmbeddingModel) -> None:
        vec = model.embed_query("test")
        assert model.dimension == len(vec)

    def test_dimension_is_384(self, model: EmbeddingModel) -> None:
        assert model.dimension == _EXPECTED_DIM

    def test_model_name_preserved(self, model: EmbeddingModel) -> None:
        assert model.model_name == _MODEL_NAME


# ── Singleton / caching ───────────────────────────────────────────────────────


class TestSingleton:
    def test_get_embedding_model_returns_same_instance(self) -> None:
        m1 = get_embedding_model(_MODEL_NAME)
        m2 = get_embedding_model(_MODEL_NAME)
        assert m1 is m2

    def test_get_embedding_model_with_explicit_name(self) -> None:
        m = get_embedding_model(_MODEL_NAME)
        assert m.model_name == _MODEL_NAME
        assert isinstance(m, EmbeddingModel)
