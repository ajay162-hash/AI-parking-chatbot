"""ChromaDB vector store for static parking-facility knowledge.

Wraps a ChromaDB persistent client and exposes three operations:

* :func:`get_collection` — create-or-get the named collection.
* :func:`ingest_documents` — add document chunks with embeddings and metadata.
* :func:`semantic_search` — query the collection and return scored results.

All functions are synchronous (ChromaDB's Python client is sync).

Typical usage::

    from parking_chatbot.db.vector_store import get_collection, ingest_documents, semantic_search
    from parking_chatbot.rag.embeddings import get_embedding_model

    col = get_collection()
    ingest_documents(col, docs, get_embedding_model())
    results = semantic_search(col, "what are the opening hours?", get_embedding_model())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
from chromadb import Collection

from parking_chatbot.rag.embeddings import EmbeddingModel


# ── Data types ────────────────────────────────────────────────────────────────


@dataclass
class Document:
    """A single text chunk ready for ingestion into ChromaDB.

    Parameters
    ----------
    doc_id:
        Stable, unique identifier (e.g. ``"hours_weekday"``).
    content:
        The raw text to embed and store.
    metadata:
        Arbitrary key/value pairs stored alongside the embedding
        (e.g. ``{"category": "hours", "title": "Weekday Hours"}``).
    """

    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single result returned by :func:`semantic_search`.

    Parameters
    ----------
    doc_id:
        The stable document identifier.
    content:
        The original text content of the document.
    metadata:
        The metadata stored alongside the document.
    distance:
        ChromaDB cosine distance (1 − cosine_similarity).  Range 0–2;
        lower → more similar.  Values below ~0.5 indicate strong semantic
        relevance for ``all-MiniLM-L6-v2``.
    """

    doc_id: str
    content: str
    metadata: dict[str, Any]
    distance: float


# ── Client / collection helpers ───────────────────────────────────────────────


def _make_client(persist_dir: Path | str) -> chromadb.PersistentClient:
    """Create a ChromaDB :class:`PersistentClient` at *persist_dir*."""
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_dir))


def get_collection(
    persist_dir: Path | str | None = None,
    collection_name: str = "parking_knowledge",
) -> Collection:
    """Create-or-get the ChromaDB collection for parking knowledge.

    Parameters
    ----------
    persist_dir:
        Directory for ChromaDB storage.  Defaults to the value from
        :func:`~parking_chatbot.config.get_settings`.
    collection_name:
        Name of the ChromaDB collection.

    Returns
    -------
    chromadb.Collection
        The existing or newly created collection.
    """
    if persist_dir is None:
        from parking_chatbot.config import get_settings  # noqa: PLC0415
        persist_dir = get_settings().chroma_persist_dir

    client = _make_client(persist_dir)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


# ── Ingest ────────────────────────────────────────────────────────────────────


def ingest_documents(
    collection: Collection,
    documents: list[Document],
    embedding_model: EmbeddingModel,
    *,
    batch_size: int = 64,
) -> dict[str, int]:
    """Embed and upsert *documents* into *collection*.

    Existing documents with the same ``doc_id`` are updated (upsert
    semantics) so the operation is idempotent and safe to re-run.

    Parameters
    ----------
    collection:
        Target ChromaDB collection.
    documents:
        List of :class:`Document` objects to ingest.
    embedding_model:
        The model used to compute embeddings.
    batch_size:
        Number of documents to upsert per ChromaDB call.

    Returns
    -------
    dict[str, int]
        Summary with keys ``upserted`` and ``total`` (collection size after).
    """
    if not documents:
        return {"upserted": 0, "total": collection.count()}

    # Process in batches to avoid memory spikes for large corpora.
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        ids = [d.doc_id for d in batch]
        texts = [d.content for d in batch]
        metadatas = [d.metadata for d in batch]
        embeddings = embedding_model.embed_texts(texts)

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    return {"upserted": len(documents), "total": collection.count()}


# ── Search ────────────────────────────────────────────────────────────────────


def semantic_search(
    collection: Collection,
    query: str,
    embedding_model: EmbeddingModel,
    top_k: int = 5,
    *,
    where: dict[str, Any] | None = None,
) -> list[SearchResult]:
    """Query the collection and return the top-k most relevant documents.

    Parameters
    ----------
    collection:
        Source ChromaDB collection.
    query:
        Natural-language search query.
    embedding_model:
        The model used to embed the query.
    top_k:
        Maximum number of results to return.  Clamped to the collection
        size if necessary.
    where:
        Optional ChromaDB metadata filter (e.g. ``{"category": "hours"}``).

    Returns
    -------
    list[SearchResult]
        Results ordered by ascending L2 distance (most relevant first).
    """
    n_docs = collection.count()
    if n_docs == 0:
        return []

    k = min(top_k, n_docs)
    query_vec = embedding_model.embed_query(query)

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    raw = collection.query(**kwargs)

    results: list[SearchResult] = []
    for doc_id, text, meta, dist in zip(
        raw["ids"][0],
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
    ):
        results.append(
            SearchResult(
                doc_id=doc_id,
                content=text,
                metadata=meta,
                distance=dist,
            )
        )

    return results
