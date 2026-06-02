"""Embedding model wrapper for sentence-transformers.

Provides a thin, cache-friendly interface around ``sentence-transformers``
so the rest of the codebase never imports that library directly.

Typical usage::

    model = get_embedding_model()          # cached singleton
    vec   = model.embed_query("parking?")  # list[float] length 384
    vecs  = model.embed_texts(["a", "b"])  # list[list[float]]
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence


class EmbeddingModel:
    """Lazy-loading wrapper around a ``SentenceTransformer`` model.

    The underlying model is downloaded and loaded on the first call to
    :meth:`embed_texts` or :meth:`embed_query`.  Subsequent calls reuse
    the in-memory model.

    Parameters
    ----------
    model_name:
        Hugging Face model identifier.  Defaults to ``all-MiniLM-L6-v2``
        (384-dimensional embeddings, ~80 MB download).
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None  # loaded lazily

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self):
        """Load the model on first access (thread-safe for single-threaded use)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # noqa: PLC0415
            self._model = SentenceTransformer(self._model_name)
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts.

        Parameters
        ----------
        texts:
            Non-empty sequence of strings to embed.

        Returns
        -------
        list[list[float]]
            One float vector per input text.  All vectors have length
            :attr:`dimension`.

        Raises
        ------
        ValueError
            If *texts* is empty.
        """
        if not texts:
            raise ValueError("texts must be non-empty")
        model = self._load()
        embeddings = model.encode(list(texts), convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Convenience wrapper around :meth:`embed_texts`.

        Parameters
        ----------
        query:
            The search query to embed.

        Returns
        -------
        list[float]
            Float vector of length :attr:`dimension`.
        """
        return self.embed_texts([query])[0]

    @property
    def dimension(self) -> int:
        """Embedding vector dimension (loads the model if not yet loaded)."""
        m = self._load()
        # sentence-transformers >=3.x renamed this method; fall back for older versions.
        getter = getattr(m, "get_embedding_dimension", None) or getattr(
            m, "get_sentence_embedding_dimension"
        )
        return getter()

    @property
    def model_name(self) -> str:
        """The Hugging Face model identifier used by this instance."""
        return self._model_name


# ── Module-level singleton ────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> EmbeddingModel:
    """Return a cached :class:`EmbeddingModel` instance.

    The model is shared across the entire process and loaded lazily on first
    use.  Pass *model_name* to override the default from
    :func:`~parking_chatbot.config.get_settings`.

    Parameters
    ----------
    model_name:
        Optional override for the Hugging Face model name.  When ``None``
        the value from ``Settings.embedding_model`` is used.

    Returns
    -------
    EmbeddingModel
        A cached, lazily-loaded embedding model instance.
    """
    if model_name is None:
        from parking_chatbot.config import get_settings  # noqa: PLC0415
        model_name = get_settings().embedding_model
    return EmbeddingModel(model_name)
