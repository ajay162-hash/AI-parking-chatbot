"""RAG retriever: query ChromaDB and return formatted context for the LLM.

This module is the single entry-point the agent uses to answer
knowledge-base questions.  It wraps :func:`~parking_chatbot.db.vector_store.semantic_search`
and formats the results into a plain text block suitable for injection
into a prompt.

Typical usage::

    retriever = get_retriever()
    context   = retriever.retrieve("What are the opening hours on Saturday?")
    # context is a human-readable string with the top-k relevant chunks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from parking_chatbot.db.vector_store import (
    SearchResult,
    get_collection,
    semantic_search,
)
from parking_chatbot.rag.embeddings import EmbeddingModel, get_embedding_model


# ── Result type ───────────────────────────────────────────────────────────────


@dataclass
class RetrievalResult:
    """The output of a single retrieval call.

    Parameters
    ----------
    query:
        The original query string.
    context:
        Formatted context string ready to inject into a prompt.
    sources:
        The raw :class:`~parking_chatbot.db.vector_store.SearchResult`
        objects (for inspection / evaluation).
    """

    query: str
    context: str
    sources: list[SearchResult] = field(default_factory=list)


# ── Retriever ─────────────────────────────────────────────────────────────────


class ParkingRetriever:
    """Retrieves relevant parking-knowledge chunks from ChromaDB.

    Parameters
    ----------
    embedding_model:
        The model used to embed queries.
    chroma_dir:
        ChromaDB persistence directory.
    collection_name:
        ChromaDB collection to query.
    top_k:
        Maximum number of chunks to return per query.
    score_threshold:
        Maximum cosine distance to accept (range 0–2; lower → more similar).
        Results with distance > threshold are silently dropped.  Set to
        ``None`` to disable filtering.  Recommended default: **0.65** —
        keeps strong matches (< 0.5) and borderline hits, filters noise
        (> 0.65 for ``all-MiniLM-L6-v2``).
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        chroma_dir: Any,
        collection_name: str = "parking_knowledge",
        top_k: int = 5,
        score_threshold: float | None = None,
    ) -> None:
        self._embed_model = embedding_model
        self._collection = get_collection(
            persist_dir=chroma_dir,
            collection_name=collection_name,
        )
        self._top_k = top_k
        self._score_threshold = score_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        where: dict[str, Any] | None = None,
    ) -> RetrievalResult:
        """Search the knowledge base and return formatted context.

        Parameters
        ----------
        query:
            Natural-language question or statement to search for.
        where:
            Optional ChromaDB metadata filter passed through to
            :func:`~parking_chatbot.db.vector_store.semantic_search`.

        Returns
        -------
        RetrievalResult
            Contains the formatted ``context`` string and raw ``sources``.
        """
        raw: list[SearchResult] = semantic_search(
            self._collection,
            query,
            self._embed_model,
            top_k=self._top_k,
            where=where,
        )

        # Optional distance-based filtering.
        if self._score_threshold is not None:
            raw = [r for r in raw if r.distance <= self._score_threshold]

        context = self._format_context(raw)
        return RetrievalResult(query=query, context=context, sources=raw)

    def retrieve_context(self, query: str, **kwargs: Any) -> str:
        """Convenience wrapper — returns only the formatted context string."""
        return self.retrieve(query, **kwargs).context

    @property
    def collection_size(self) -> int:
        """Number of documents in the underlying ChromaDB collection."""
        return self._collection.count()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_context(results: list[SearchResult]) -> str:
        """Format a list of search results into a prompt-ready context block.

        Each chunk is prefixed with its title (if present in metadata) and
        separated by a blank line.  Returns an empty string when *results*
        is empty.
        """
        if not results:
            return ""

        parts: list[str] = []
        for i, r in enumerate(results, start=1):
            title = r.metadata.get("title", r.doc_id)
            parts.append(f"[{i}] {title}\n{r.content}")

        return "\n\n".join(parts)


# ── Module-level singleton ────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_retriever(
    model_name: str | None = None,
    top_k: int | None = None,
    score_threshold: float | None = 0.70,
) -> ParkingRetriever:
    """Return a cached :class:`ParkingRetriever` backed by the real ChromaDB.

    Uses paths and defaults from
    :func:`~parking_chatbot.config.get_settings`.

    The default ``score_threshold=0.70`` is calibrated for
    ``all-MiniLM-L6-v2`` with cosine distance:

    * < 0.50 — strong semantic match
    * 0.50–0.65 — relevant context worth including
    * 0.65–0.70 — acceptable; covers phrasing variations (e.g. "your hours")
    * > 0.70 — distant / likely noise; filtered out by default

    Parameters
    ----------
    model_name:
        Optional override for the embedding model.
    top_k:
        Optional override for the number of results.
    score_threshold:
        Optional cosine-distance cut-off.  Pass ``None`` to disable
        filtering entirely.

    Returns
    -------
    ParkingRetriever
        Cached retriever instance (shared across the process).
    """
    from parking_chatbot.config import get_settings  # noqa: PLC0415

    settings = get_settings()
    embed_model = get_embedding_model(model_name)
    k = top_k if top_k is not None else settings.retriever_top_k

    return ParkingRetriever(
        embedding_model=embed_model,
        chroma_dir=settings.chroma_persist_dir,
        top_k=k,
        score_threshold=score_threshold,
    )
