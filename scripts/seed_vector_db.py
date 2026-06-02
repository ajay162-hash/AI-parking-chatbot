"""Seed script: ingest static parking knowledge into ChromaDB.

Reads all JSON files from ``data/static/``, converts each document chunk
into a :class:`~parking_chatbot.db.vector_store.Document`, embeds them
with ``all-MiniLM-L6-v2``, and upserts them into the ChromaDB collection.

Safe to re-run — ChromaDB upsert overwrites existing documents with the
same ``doc_id``, so the operation is idempotent.

Run with::

    python scripts/seed_vector_db.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Make src/ importable when executed directly.
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from parking_chatbot.config import get_settings
from parking_chatbot.db.vector_store import Document, get_collection, ingest_documents
from parking_chatbot.rag.embeddings import get_embedding_model

# ── Helpers ───────────────────────────────────────────────────────────────────


def load_static_documents(static_dir: Path) -> list[Document]:
    """Load all JSON files in *static_dir* and return a flat list of Documents.

    Each JSON file must contain a list of objects with at minimum:
    ``doc_id`` and ``content`` keys.  All other keys are stored as metadata.

    Parameters
    ----------
    static_dir:
        Directory containing the static JSON knowledge files.

    Returns
    -------
    list[Document]
        Flat list of all document chunks across all files.

    Raises
    ------
    FileNotFoundError
        If *static_dir* does not exist.
    ValueError
        If any JSON object is missing ``doc_id`` or ``content``.
    """
    if not static_dir.exists():
        raise FileNotFoundError(f"Static data directory not found: {static_dir}")

    documents: list[Document] = []
    for json_file in sorted(static_dir.glob("*.json")):
        raw: list[dict] = json.loads(json_file.read_text(encoding="utf-8"))
        for obj in raw:
            if "doc_id" not in obj:
                raise ValueError(f"Missing 'doc_id' in {json_file.name}: {obj!r}")
            if "content" not in obj:
                raise ValueError(f"Missing 'content' in {json_file.name}: {obj!r}")
            # Everything except doc_id and content becomes metadata.
            metadata = {k: v for k, v in obj.items() if k not in {"doc_id", "content"}}
            documents.append(
                Document(
                    doc_id=obj["doc_id"],
                    content=obj["content"],
                    metadata=metadata,
                )
            )
    return documents


def seed_vector_db(
    static_dir: Path | None = None,
    chroma_dir: Path | None = None,
    collection_name: str = "parking_knowledge",
    model_name: str | None = None,
) -> dict[str, int]:
    """Load static JSON docs, embed them, and upsert into ChromaDB.

    Parameters
    ----------
    static_dir:
        Path to the ``data/static/`` directory.  Defaults to the value
        from ``Settings.static_data_dir``.
    chroma_dir:
        Path for ChromaDB persistence.  Defaults to
        ``Settings.chroma_persist_dir``.
    collection_name:
        ChromaDB collection name.
    model_name:
        Optional override for the embedding model name.

    Returns
    -------
    dict[str, int]
        Summary with keys ``loaded``, ``upserted``, and ``total``
        (collection size after seeding).
    """
    settings = get_settings()
    if static_dir is None:
        static_dir = settings.static_data_dir
    if chroma_dir is None:
        chroma_dir = settings.chroma_persist_dir

    documents = load_static_documents(static_dir)
    embed_model = get_embedding_model(model_name)
    collection = get_collection(persist_dir=chroma_dir, collection_name=collection_name)
    summary = ingest_documents(collection, documents, embed_model)

    return {
        "loaded": len(documents),
        "upserted": summary["upserted"],
        "total": summary["total"],
    }


# ── CLI entry point ───────────────────────────────────────────────────────────


def _main() -> None:
    settings = get_settings()
    sep = "─" * 54

    print(f"\n{sep}")
    print("  ChromaDB Seed — Static Parking Knowledge")
    print(sep)
    print(f"  Static dir  : {settings.static_data_dir}")
    print(f"  Chroma dir  : {settings.chroma_persist_dir}")
    print(f"  Embed model : {settings.embedding_model}")

    summary = seed_vector_db()

    print(f"\n  Docs loaded  : {summary['loaded']:>3}")
    print(f"  Upserted     : {summary['upserted']:>3}")
    print(f"  Total in DB  : {summary['total']:>3}")
    print(f"{sep}\n")


if __name__ == "__main__":
    _main()
