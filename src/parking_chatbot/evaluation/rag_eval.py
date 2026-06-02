"""RAG evaluation — Recall@K, Precision@K, and retrieval latency.

This module provides a small but rigorous evaluation harness for the
parking chatbot's retrieval pipeline.  It is the **required Stage 1 outcome**
defined in the project specification.

Usage
-----
Run directly from the project root (venv active)::

    python -m parking_chatbot.evaluation.rag_eval

Or from a script::

    python scripts/run_rag_eval.py

Output
------
Results are printed to stdout in a human-readable table and also saved to
``data/eval/rag_eval_report.json`` as a machine-readable artefact.

Metrics
-------
Recall@K
    Fraction of relevant documents that appear in the top-K results.
    ``Recall@K = |relevant ∩ retrieved_K| / |relevant|``
Precision@K
    Fraction of retrieved top-K results that are relevant.
    ``Precision@K = |relevant ∩ retrieved_K| / K``
Mean Reciprocal Rank (MRR)
    Average of 1 / rank of the first relevant document across all queries.
Latency (ms)
    Wall-clock time for each retrieval call, plus mean/P95 across the set.

Labeled query set
-----------------
Each entry has:
* ``query`` — natural language question
* ``relevant_categories`` — set of ChromaDB ``category`` metadata values
  that are correct answers for this query
* ``relevant_doc_ids`` — explicit doc IDs that MUST appear in top results
  (empty list = only category-level check is performed)
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from parking_chatbot.config import get_settings
from parking_chatbot.db.vector_store import get_collection, semantic_search
from parking_chatbot.rag.embeddings import get_embedding_model

# ---------------------------------------------------------------------------
# Labeled evaluation set
# ---------------------------------------------------------------------------

EVAL_QUERIES: list[dict] = [
    {
        "query": "What are the working hours?",
        "relevant_categories": ["hours"],
        "relevant_doc_ids": [],
    },
    {
        "query": "When does the parking open on weekdays?",
        "relevant_categories": ["hours"],
        "relevant_doc_ids": ["hours_weekday"],
    },
    {
        "query": "How much does EV charging cost?",
        "relevant_categories": ["pricing"],
        "relevant_doc_ids": ["pricing_ev"],
    },
    {
        "query": "What is the hourly parking rate?",
        "relevant_categories": ["pricing"],
        "relevant_doc_ids": [],
    },
    {
        "query": "Where is the parking located?",
        "relevant_categories": ["location"],
        "relevant_doc_ids": ["location_address"],
    },
    {
        "query": "How do I get there by public transport?",
        "relevant_categories": ["location"],
        "relevant_doc_ids": ["location_public_transport"],
    },
    {
        "query": "Can I reserve a disabled parking space?",
        "relevant_categories": ["pricing", "booking"],
        "relevant_doc_ids": [],
    },
    {
        "query": "How do I make a reservation?",
        "relevant_categories": ["booking"],
        "relevant_doc_ids": ["booking_how_to_book"],
    },
    {
        "query": "What is the cancellation policy?",
        "relevant_categories": ["booking"],
        "relevant_doc_ids": ["booking_cancellation"],
    },
    {
        "query": "What payment methods are accepted?",
        "relevant_categories": ["pricing"],
        "relevant_doc_ids": ["pricing_payment", "pricing_payment_summary"],
    },
]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    query: str
    k: int
    relevant_categories: list[str]
    relevant_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    retrieved_categories: list[str]
    distances: list[float]
    latency_ms: float
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float


@dataclass
class EvalReport:
    k: int
    num_queries: int
    mean_precision: float
    mean_recall: float
    mrr: float
    mean_latency_ms: float
    p95_latency_ms: float
    query_results: list[QueryResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _is_relevant(doc_id: str, category: str, relevant_categories: list[str], relevant_doc_ids: list[str]) -> bool:
    """Return True if a retrieved document is considered relevant."""
    if relevant_doc_ids and doc_id in relevant_doc_ids:
        return True
    if category in relevant_categories:
        return True
    return False


def _precision_at_k(retrieved: list[dict], relevant_categories: list[str], relevant_doc_ids: list[str]) -> float:
    if not retrieved:
        return 0.0
    hits = sum(
        1 for r in retrieved
        if _is_relevant(r["doc_id"], r["category"], relevant_categories, relevant_doc_ids)
    )
    return hits / len(retrieved)


def _recall_at_k(retrieved: list[dict], relevant_doc_ids: list[str], relevant_categories: list[str]) -> float:
    """Category-level recall: did we retrieve at least one doc per relevant category?"""
    if not relevant_categories:
        return 1.0
    retrieved_cats = {r["category"] for r in retrieved}
    hit_cats = sum(1 for c in relevant_categories if c in retrieved_cats)
    return hit_cats / len(relevant_categories)


def _reciprocal_rank(retrieved: list[dict], relevant_categories: list[str], relevant_doc_ids: list[str]) -> float:
    for rank, r in enumerate(retrieved, start=1):
        if _is_relevant(r["doc_id"], r["category"], relevant_categories, relevant_doc_ids):
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


def run_evaluation(
    k: int = 5,
    score_threshold: Optional[float] = None,
    chroma_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> EvalReport:
    """Run the full evaluation suite and return an :class:`EvalReport`.

    Parameters
    ----------
    k:
        Number of top documents to retrieve per query.
    score_threshold:
        Optional cosine distance cutoff.  Documents with distance > threshold
        are excluded from the retrieved set before computing metrics.
    chroma_dir:
        Override the ChromaDB directory (useful for tests with fixtures).
    output_path:
        Where to save the JSON report.  Defaults to
        ``data/eval/rag_eval_report.json``.
    """
    settings = get_settings()
    persist_dir = chroma_dir or settings.chroma_persist_dir
    embed_model = get_embedding_model()
    collection = get_collection(persist_dir=persist_dir)

    query_results: list[QueryResult] = []
    latencies: list[float] = []

    for entry in EVAL_QUERIES:
        query = entry["query"]
        rel_cats = entry["relevant_categories"]
        rel_ids = entry["relevant_doc_ids"]

        t0 = time.perf_counter()
        raw_results = semantic_search(collection, query, embed_model, top_k=k)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        # Apply threshold filter if specified
        if score_threshold is not None:
            raw_results = [r for r in raw_results if r.distance <= score_threshold]

        retrieved = [
            {
                "doc_id": r.doc_id,
                "category": r.metadata.get("category", ""),
                "distance": r.distance,
            }
            for r in raw_results
        ]

        prec = _precision_at_k(retrieved, rel_cats, rel_ids)
        rec = _recall_at_k(retrieved, rel_ids, rel_cats)
        rr = _reciprocal_rank(retrieved, rel_cats, rel_ids)

        query_results.append(
            QueryResult(
                query=query,
                k=k,
                relevant_categories=rel_cats,
                relevant_doc_ids=rel_ids,
                retrieved_doc_ids=[r["doc_id"] for r in retrieved],
                retrieved_categories=[r["category"] for r in retrieved],
                distances=[round(r["distance"], 4) for r in retrieved],
                latency_ms=round(latency_ms, 2),
                precision_at_k=round(prec, 4),
                recall_at_k=round(rec, 4),
                reciprocal_rank=round(rr, 4),
            )
        )

    mean_prec = statistics.mean(r.precision_at_k for r in query_results)
    mean_rec = statistics.mean(r.recall_at_k for r in query_results)
    mrr = statistics.mean(r.reciprocal_rank for r in query_results)
    mean_lat = statistics.mean(latencies)
    p95_lat = sorted(latencies)[int(0.95 * len(latencies)) - 1]

    report = EvalReport(
        k=k,
        num_queries=len(query_results),
        mean_precision=round(mean_prec, 4),
        mean_recall=round(mean_rec, 4),
        mrr=round(mrr, 4),
        mean_latency_ms=round(mean_lat, 2),
        p95_latency_ms=round(p95_lat, 2),
        query_results=query_results,
    )

    # Persist report
    if output_path is None:
        output_path = settings.project_root / "data" / "eval" / "rag_eval_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(asdict(report), fh, indent=2)

    return report


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------


def print_report(report: EvalReport) -> None:
    """Print a human-readable evaluation report to stdout."""
    sep = "─" * 72

    print(f"\n{sep}")
    print(f"  RAG Evaluation Report  (K={report.k}, queries={report.num_queries})")
    print(sep)
    print(f"  Mean Precision@{report.k}  : {report.mean_precision:.4f}")
    print(f"  Mean Recall@{report.k}    : {report.mean_recall:.4f}")
    print(f"  MRR               : {report.mrr:.4f}")
    print(f"  Mean latency      : {report.mean_latency_ms:.1f} ms")
    print(f"  P95  latency      : {report.p95_latency_ms:.1f} ms")
    print(sep)
    print(f"  {'Query':<45} {'P@K':>6} {'R@K':>6} {'RR':>6} {'ms':>7}")
    print(sep)
    for qr in report.query_results:
        q = qr.query[:44]
        print(
            f"  {q:<45} {qr.precision_at_k:>6.3f} {qr.recall_at_k:>6.3f} "
            f"{qr.reciprocal_rank:>6.3f} {qr.latency_ms:>6.1f}"
        )
    print(sep)
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run evaluation and print report."""
    import sys

    k = 5
    threshold = 0.65

    print(f"Running RAG evaluation: K={k}, score_threshold={threshold} …")
    report = run_evaluation(k=k, score_threshold=threshold)
    print_report(report)

    settings = get_settings()
    report_path = settings.project_root / "data" / "eval" / "rag_eval_report.json"
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
