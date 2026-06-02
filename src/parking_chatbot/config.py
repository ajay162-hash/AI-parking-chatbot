"""Application configuration using pydantic-settings.

All settings are loaded from environment variables or a ``.env`` file
located at the project root.  Use :func:`get_settings` everywhere —
it returns a cached singleton so the ``.env`` file is read only once
per process.

To reset the cache in tests::

    from parking_chatbot.config import get_settings
    get_settings.cache_clear()
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve project root at import time:
#   src/parking_chatbot/config.py  → parents[0] = src/parking_chatbot/
#                                  → parents[1] = src/
#                                  → parents[2] = <project root>
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed, validated application settings.

    Every field provides a safe default so the application starts without
    a ``.env`` file.  ``groq_api_key`` falls back to a placeholder that
    must be replaced for any live LLM call.
    """

    model_config = SettingsConfigDict(
        env_file=_PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────

    groq_api_key: SecretStr = Field(
        default=SecretStr("change-me"),
        description=(
            "Groq API key.  Set GROQ_API_KEY in your .env file.  "
            "Stored as SecretStr so it is never printed in logs or repr output."
        ),
    )
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq chat-completion model identifier.",
    )

    # ── Embeddings ────────────────────────────────────────────────────────────

    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description=(
            "sentence-transformers model name.  "
            "Downloaded from HuggingFace on first use (~80 MB)."
        ),
    )

    # ── Paths ─────────────────────────────────────────────────────────────────

    project_root: Path = Field(
        default=_PROJECT_ROOT,
        description="Absolute path to the project root directory.",
    )
    sqlite_path: Path = Field(
        default=_PROJECT_ROOT / "data" / "dynamic" / "parking.db",
        description="SQLite database file.  Parent directory is created automatically.",
    )
    chroma_persist_dir: Path = Field(
        default=_PROJECT_ROOT / "data" / "chroma",
        description="ChromaDB on-disk persistence directory.",
    )
    static_data_dir: Path = Field(
        default=_PROJECT_ROOT / "data" / "static",
        description="Directory containing the static JSON knowledge files.",
    )

    # ── RAG ──────────────────────────────────────────────────────────────────

    retriever_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of documents returned per retrieval query.",
    )

    # ── PII ──────────────────────────────────────────────────────────────────

    pii_backend: str = Field(
        default="regex",
        description=(
            "PII filter backend to use.  "
            "'regex' — zero extra dependencies, safe for CI and tests.  "
            "'presidio' — Microsoft Presidio + spaCy NER model (~500 MB download)."
        ),
    )

    # ── App ───────────────────────────────────────────────────────────────────

    log_level: str = Field(
        default="INFO",
        description="Python logging level: DEBUG | INFO | WARNING | ERROR.",
    )
    app_env: str = Field(
        default="development",
        description="Runtime environment: development | test | production.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached :class:`Settings` singleton.

    The instance is constructed once and reused for the entire process
    lifetime.  Call ``get_settings.cache_clear()`` in pytest fixtures to
    obtain a fresh instance after mutating environment variables with
    ``monkeypatch``.

    Returns
    -------
    Settings
        The application settings singleton.
    """
    return Settings()
