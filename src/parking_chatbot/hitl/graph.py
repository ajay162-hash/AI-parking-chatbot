"""LangGraph compiled StateGraph for the HITL reservation-approval agent.

Graph topology
--------------
::

    START
      │
      ▼
    collect_node ──────────────────────────────────────────────────────┐
      │ (fields_complete?)                                             │
      │ yes                                                            │
      ▼                                                                │
    validate_node ──► (collect_error?) ──yes──► collect_node (loop)   │
      │ no error                                                       │
      ▼                                                                │
    availability_node ──► (collect_error?) ──yes──► collect_node ─────┘
      │ no error
      ▼
    approval_node  ◄──── interrupt() ────► human approver
      │
      ├── "approve" ──► approved_node ──► (collect_error?) ──yes──► collect_node
      │                       │ no error                                  │
      │                       ▼                                           │
      │                      END                                          │
      └── "refuse"  ──► refused_node ──► END                             │
                                                                          │
    (user sends next message → START → collect_node) ◄────────────────┘

Key design decisions
--------------------
* ``collect_node`` only routes to ``validate_node`` once **all six** collection
  fields are non-empty.  On every incomplete turn it routes to ``END``, allowing
  LangGraph to suspend and wait for the next user message.
* ``validate_node`` loops back to ``collect_node`` on any cross-field error so
  the LLM can ask the user to correct the offending value.
* ``availability_node`` loops back to ``collect_node`` when the requested space
  is unavailable; it surfaces alternatives via ``available_alternatives`` so the
  LLM can present them to the user.
* ``approval_node`` uses ``interrupt()`` — the graph suspends here until a human
  approver calls ``graph.invoke(Command(resume=...), config)``.
* ``approved_node`` performs a **double-booking guard** re-check before writing
  to SQLite.  If the slot was taken while the approver was deliberating the node
  sets ``collect_error`` and loops back to collection.
* ``refused_node`` resets only the approval-phase fields so the user's personal
  details are preserved for a potential retry.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from parking_chatbot.hitl.nodes import (
    approval_node,
    approved_node,
    availability_node,
    collect_node,
    refused_node,
    validate_node,
)
from parking_chatbot.hitl.state import HitlState, fields_complete


# ---------------------------------------------------------------------------
# Edge conditions (pure functions — no side effects)
# ---------------------------------------------------------------------------


def _after_collect(state: HitlState) -> Literal["validate", "__end__"]:
    """Route to ``validate`` once all six collection fields are set; else ``END``.

    Returning ``END`` suspends the graph so LangGraph can wait for the user's
    next message.
    """
    if fields_complete(state):
        return "validate"
    return END  # type: ignore[return-value]


def _after_validate(state: HitlState) -> Literal["collect", "availability"]:
    """Loop back to ``collect`` on validation error; else proceed to availability check."""
    if state.get("collect_error"):
        return "collect"
    return "availability"


def _after_availability(state: HitlState) -> Literal["collect", "approval"]:
    """Loop back to ``collect`` when the space is unavailable; else go to approval."""
    if state.get("collect_error"):
        return "collect"
    return "approval"


def _after_approval(state: HitlState) -> Literal["approved", "refused"]:
    """Route to ``approved`` or ``refused`` based on the human approver's decision."""
    decision = (state.get("approval_decision") or "refuse").lower().strip()
    if decision == "approve":
        return "approved"
    return "refused"


def _after_approved(state: HitlState) -> Literal["collect", "__end__"]:
    """Loop back to ``collect`` if a double-booking was detected; else finish."""
    if state.get("collect_error"):
        return "collect"
    return END  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_hitl_graph(
    checkpointer: MemorySaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the HITL reservation-approval graph.

    Parameters
    ----------
    checkpointer:
        A :class:`~langgraph.checkpoint.memory.MemorySaver` instance to use
        for state persistence across turns and across the interrupt/resume
        boundary.

        * Pass a ``MemorySaver()`` for **standalone** use (``hitl_demo.py``,
          direct unit / integration tests).
        * Pass ``None`` (the default) when embedding this graph as a
          sub-graph node inside the supervisor graph.  The parent graph's
          checkpointer then owns all state persistence, including the
          interrupt/resume boundary — ``interrupt()`` still works correctly
          because LangGraph propagates it to the nearest ancestor that has
          a checkpointer.

    Returns
    -------
    CompiledStateGraph
        A compiled LangGraph graph ready for ``invoke()`` / ``stream()``
        calls.  When used standalone, each call must include a ``config``
        dict with a unique ``thread_id`` to scope the checkpoint::

            config = {"configurable": {"thread_id": "session-abc"}}
            graph.invoke({"messages": [HumanMessage("...")]}, config)
    """
    g = StateGraph(HitlState)

    # ── Nodes ──────────────────────────────────────────────────────────────
    g.add_node("collect", collect_node)
    g.add_node("validate", validate_node)
    g.add_node("availability", availability_node)
    g.add_node("approval", approval_node)
    g.add_node("approved", approved_node)
    g.add_node("refused", refused_node)

    # ── Entry ──────────────────────────────────────────────────────────────
    g.add_edge(START, "collect")

    # ── Conditional edges ──────────────────────────────────────────────────
    g.add_conditional_edges(
        "collect",
        _after_collect,
        {"validate": "validate", END: END},
    )
    g.add_conditional_edges(
        "validate",
        _after_validate,
        {"collect": "collect", "availability": "availability"},
    )
    g.add_conditional_edges(
        "availability",
        _after_availability,
        {"collect": "collect", "approval": "approval"},
    )
    g.add_conditional_edges(
        "approval",
        _after_approval,
        {"approved": "approved", "refused": "refused"},
    )
    g.add_conditional_edges(
        "approved",
        _after_approved,
        {"collect": "collect", END: END},
    )

    # ── Terminal edge ──────────────────────────────────────────────────────
    g.add_edge("refused", END)

    # ── Compile with optional checkpointer ────────────────────────────────
    # checkpointer=None → compile without one (parent graph provides it).
    # checkpointer=MemorySaver() → standalone use with its own saver.
    if checkpointer is not None:
        return g.compile(checkpointer=checkpointer)
    return g.compile()


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_hitl_graph() -> CompiledStateGraph:
    """Return a cached, compiled HITL graph backed by a shared ``MemorySaver``.

    Useful for single-process deployments.  For multi-tenant or test
    scenarios that need isolated checkpoints, call :func:`build_hitl_graph`
    directly with a fresh checkpointer::

        graph = build_hitl_graph(MemorySaver())

    To clear the cache::

        get_hitl_graph.cache_clear()
    """
    return build_hitl_graph(MemorySaver())
