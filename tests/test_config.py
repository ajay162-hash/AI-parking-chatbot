"""Tests for src/parking_chatbot/config.py

Coverage
--------
- Default field values (model names, integers, strings)
- Path fields return ``pathlib.Path`` objects
- ``groq_api_key`` is stored as ``SecretStr`` and redacted in repr
- Environment-variable overrides are respected
- Pydantic validation rejects out-of-range values
- ``get_settings()`` returns the same cached singleton
- Cache-clear produces a distinct new instance
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from parking_chatbot.config import Settings, get_settings


# ─────────────────────────────────────────────────────────────────────────────
# Default values
# ─────────────────────────────────────────────────────────────────────────────


class TestDefaults:
    """Settings() with no env-vars must expose correct out-of-box defaults."""

    def test_groq_model(self):
        assert Settings().groq_model == "llama-3.3-70b-versatile"

    def test_embedding_model(self):
        assert Settings().embedding_model == "all-MiniLM-L6-v2"

    def test_retriever_top_k(self):
        assert Settings().retriever_top_k == 5

    def test_pii_backend_is_regex(self):
        """Regex must be the default so tests never require the spaCy model."""
        assert Settings().pii_backend == "regex"

    def test_app_env_is_development(self):
        assert Settings().app_env == "development"

    def test_log_level_is_info(self):
        assert Settings().log_level == "INFO"

    def test_sqlite_path_is_path_object(self):
        assert isinstance(Settings().sqlite_path, Path)

    def test_chroma_persist_dir_is_path_object(self):
        assert isinstance(Settings().chroma_persist_dir, Path)

    def test_static_data_dir_is_path_object(self):
        assert isinstance(Settings().static_data_dir, Path)

    def test_project_root_is_path_object(self):
        assert isinstance(Settings().project_root, Path)

    def test_sqlite_path_ends_with_expected_segments(self):
        p = Settings().sqlite_path
        assert p.name == "parking.db"
        assert p.parent.name == "dynamic"

    def test_static_data_dir_ends_with_static(self):
        assert Settings().static_data_dir.name == "static"


# ─────────────────────────────────────────────────────────────────────────────
# PII / secret safety
# ─────────────────────────────────────────────────────────────────────────────


class TestSecretSafety:
    """The Groq API key must never appear as plain text in repr/str output."""

    def test_key_type_is_secret_str(self):
        assert isinstance(Settings().groq_api_key, SecretStr)

    def test_key_redacted_in_model_repr(self):
        """Pydantic v2 must mask SecretStr values in the model repr."""
        s = Settings()
        assert "change-me" not in repr(s)

    def test_key_repr_shows_stars(self):
        s = Settings()
        assert "**" in repr(s.groq_api_key)

    def test_get_secret_value_returns_raw_key(self):
        """get_secret_value() is the only sanctioned path to the raw key."""
        s = Settings(groq_api_key="change-me")
        assert s.groq_api_key.get_secret_value() == "change-me"

    def test_key_not_in_str_output(self):
        assert "change-me" not in str(Settings())


# ─────────────────────────────────────────────────────────────────────────────
# Environment-variable overrides
# ─────────────────────────────────────────────────────────────────────────────


class TestEnvOverrides:
    """Env-var values must override field defaults in a fresh Settings instance."""

    def test_groq_model_override(self, monkeypatch, clear_settings_cache):
        monkeypatch.setenv("GROQ_MODEL", "mixtral-8x7b-32768")
        assert Settings().groq_model == "mixtral-8x7b-32768"

    def test_embedding_model_override(self, monkeypatch, clear_settings_cache):
        monkeypatch.setenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
        assert Settings().embedding_model == "all-mpnet-base-v2"

    def test_top_k_override(self, monkeypatch, clear_settings_cache):
        monkeypatch.setenv("RETRIEVER_TOP_K", "8")
        assert Settings().retriever_top_k == 8

    def test_pii_backend_override(self, monkeypatch, clear_settings_cache):
        monkeypatch.setenv("PII_BACKEND", "presidio")
        assert Settings().pii_backend == "presidio"

    def test_app_env_override(self, monkeypatch, clear_settings_cache):
        monkeypatch.setenv("APP_ENV", "production")
        assert Settings().app_env == "production"

    def test_groq_api_key_override(self, monkeypatch, clear_settings_cache):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-testkey123")
        assert Settings().groq_api_key.get_secret_value() == "gsk-testkey123"


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic validation
# ─────────────────────────────────────────────────────────────────────────────


class TestValidation:
    """Out-of-range values must raise ValidationError on construction."""

    def test_top_k_below_minimum_raises(self, monkeypatch):
        monkeypatch.setenv("RETRIEVER_TOP_K", "0")
        with pytest.raises(ValidationError):
            Settings()

    def test_top_k_above_maximum_raises(self, monkeypatch):
        monkeypatch.setenv("RETRIEVER_TOP_K", "21")
        with pytest.raises(ValidationError):
            Settings()


# ─────────────────────────────────────────────────────────────────────────────
# Singleton / caching
# ─────────────────────────────────────────────────────────────────────────────


class TestSingleton:
    """get_settings() must return the same object until the cache is cleared."""

    def test_returns_same_instance(self, clear_settings_cache):
        assert get_settings() is get_settings()

    def test_cache_clear_produces_new_instance(self, clear_settings_cache):
        first = get_settings()
        get_settings.cache_clear()
        second = get_settings()
        assert first is not second
