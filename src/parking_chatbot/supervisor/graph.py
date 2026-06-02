"""LangGraph compiled StateGraph for the multi-agent supervisor.

Graph topology
--------------
::

    START
      │
      ▼
    supervisor_node ─────────────────────────────────┐
      │                                               │  (closing pass)
      │ state["route"]                               │
      ├── "rag_agent"  ──► rag_agent  ──► supervisor_node ──► END
      ├── "hitl_agent" ──► hitl_agent ──► supervisor_node ──► END
      └── None         ──► END

Routing mechanics
-----------------
1.  ``supervisor_node`` inspects the incoming state and sets
    ``state["route"]`` (Option B — no ``Command`` objects).
2.  ``_after_supervisor`` reads ``route`` and selects the next node.
3.  Sub-graphs run to completion (RAG) or until ``interrupt()`` (HITL).
4.  After a sub-graph finishes, control returns to ``supervisor_node``
    via the ``rag_agent``/``hitl_agent`` → ``supervisor`` edges.
5.  ``supervisor_node`` detects ``route in {"rag_agent", "hitl_agent"}``
    (the sub-agent label is still in state), resets it to ``None``, and
    returns — the conditional edge then routes to ``END``.

HITL interrupt
--------------
When the HITL sub-graph calls ``interrupt()``, LangGraph propagates the
interrupt to the parent graph.  The parent's checkpointer (the one passed
to :func:`build_supervisor_graph`) saves the full state tree, including the
HITL sub-graph's internal state.  Resume is::

    supervisor_graph.invoke(
        Command(resume={"approval_decision": "approve"}),
        config,
    )

The HITL sub-graph is compiled **without its own checkpointer**
(``build_hitl_graph(checkpointer=None)``) so the parent's checkpointer is
the single source of truth.

State merging
-------------
Both ``rag_agent`` (``AgentState``) and ``hitl_agent`` (``HitlState``) share
the ``messages`` field, which uses the ``add_messages`` reducer in all three
state schemas.  LangGraph merges sub-graph output messages into the parent
``SupervisorState.messages`` list automatically.

HITL fields (``user_name``, ``approval_decision``, ``booking_retry_pending``
etc.) are declared with the same names in both ``HitlState`` and
``SupervisorState``.  Updates from the HITL sub-graph therefore survive the
sub-graph boundary and are persisted in the parent checkpointer.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from parking_chatbot.agent.graph import build_graph as build_rag_graph
from parking_chatbot.hitl.graph import build_hitl_graph
from parking_chatbot.supervisor.nodes import supervisor_node
from parking_chatbot.supervisor.state import SupervisorState


# ---------------------------------------------------------------------------
# Edge condition
# ---------------------------------------------------------------------------


def _after_supervisor(
    state: SupervisorState,
) -> Literal["rag_agent", "hitl_agent", "__end__"]:
    """Route based on the ``route`` field set by ``supervisor_node``.

    ``"rag_agent"``  → Stage 1 RAG information agent sub-graph
    ``"hitl_agent"`` → Stage 2 HITL booking agent sub-graph
    ``None``         → ``END`` (supervisor answered directly or closing pass)
    """
    route = state.get("route")
    if route == "rag_agent":
        return "rag_agent"
    if route == "hitl_agent":
        return "hitl_agent"
    return END  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_supervisor_graph(
    checkpointer: MemorySaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the multi-agent supervisor graph.

    Parameters
    ----------
    checkpointer:
        Checkpointer for state persistence across turns and across the
        HITL interrupt/resume boundary.  A fresh ``MemorySaver`` is created
        automatically when ``None`` is passed, so every call produces a
        fully checkpointed graph.

    Returns
    -------
    CompiledStateGraph
        Ready for ``invoke()`` / ``stream()``.  Callers must supply a
        ``config`` dict with a unique ``thread_id``::

            config = {"configurable": {"thread_id": "user-session-abc"}}
            graph.invoke({"messages": [HumanMessage("...")]}, config)
    """
    g = StateGraph(SupervisorState)

    # ── Sub-graph compilation ───────────────────────────────────────────────
    # RAG agent: stateless per-turn, no checkpointer needed.
    rag_graph = build_rag_graph()

    # HITL agent: compiled WITHOUT its own checkpointer so the parent's
    # checkpointer persists the full state tree (including across interrupt).
    hitl_graph = build_hitl_graph(checkpointer=None)

    # ── Nodes ───────────────────────────────────────────────────────────────
    g.add_node("supervisor", supervisor_node)
    g.add_node("rag_agent", rag_graph)
    g.add_node("hitl_agent", hitl_graph)

    # ── Entry ───────────────────────────────────────────────────────────────
    g.add_edge(START, "supervisor")

    # ── Routing from supervisor ─────────────────────────────────────────────
    g.add_conditional_edges(
        "supervisor",
        _after_supervisor,
        {
            "rag_agent": "rag_agent",
            "hitl_agent": "hitl_agent",
            END: END,
        },
    )

    # ── Sub-agents return to supervisor for closing pass ────────────────────
    # supervisor_node detects route∈{"rag_agent","hitl_agent"}, resets to None,
    # and the conditional edge then goes to END.
    g.add_edge("rag_agent", "supervisor")
    g.add_edge("hitl_agent", "supervisor")

    # ── Compile ─────────────────────────────────────────────────────────────
    cp = checkpointer if checkpointer is not None else MemorySaver()
    return g.compile(checkpointer=cp)


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_supervisor_graph() -> CompiledStateGraph:
    """Return a cached supervisor graph backed by a shared ``MemorySaver``.

    For isolated test sessions, call :func:`build_supervisor_graph` directly
    with a fresh checkpointer::

        graph = build_supervisor_graph(MemorySaver())

    To clear the cache::

        get_supervisor_graph.cache_clear()
    """
    return build_supervisor_graph()
