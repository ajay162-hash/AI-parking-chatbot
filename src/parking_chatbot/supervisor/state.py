"""LangGraph state definition for the multi-agent supervisor.

:class:`SupervisorState` is a superset of :class:`~parking_chatbot.hitl.state.HitlState`.
All HITL fields are declared here with the **same names** so that when the
HITL sub-graph node returns its final state, LangGraph's field-merging
mechanism carries those values up into the parent supervisor state and the
parent checkpointer persists them across the interrupt/resume boundary.

Routing field
-------------
``route`` is set by :func:`~parking_chatbot.supervisor.nodes.supervisor_node`
to indicate which sub-graph (or ``None`` for "done") should run next.  The
conditional edge ``_after_supervisor`` in ``graph.py`` reads this field to
choose the next node.

Retry-after-refuse
------------------
``booking_retry_pending`` is set to ``True`` by
:func:`~parking_chatbot.hitl.nodes.refused_node` (inside the HITL sub-graph)
and propagated to the supervisor state through the shared-field merge.
:func:`~parking_chatbot.supervisor.nodes.supervisor_node` checks this flag
**before** any LLM call and short-circuits to ``route = "hitl_agent"``,
preserving the HITL collection fields for a seamless retry.
"""

from __future__ import annotations

from typing import Annotated, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class SupervisorState(TypedDict, total=False):
    """Mutable state for the top-level multi-agent supervisor.

    Fields
    ------
    messages:
        Full conversation history shared across all agents.  Uses the
        ``add_messages`` reducer so entries accumulate rather than replace.
    route:
        Set by ``supervisor_node`` to direct the conditional edge.
        ``"rag_agent"`` delegates to the RAG information agent,
        ``"hitl_agent"`` delegates to the HITL booking agent,
        ``None`` means the supervisor answered directly (→ ``END``).
    booking_retry_pending:
        Set by ``refused_node`` (HITL sub-graph) to signal that the user's
        next message should bypass LLM routing and go directly to HITL.
        Cleared by ``supervisor_node`` when it consumes the signal.

    HITL fields (shared names with HitlState)
    ------------------------------------------
    The following fields are copied verbatim from :class:`HitlState` so that
    LangGraph's sub-graph output merging preserves HITL state in the parent
    checkpointer.  They must not be renamed without updating ``HitlState`` too.
    """

    messages: Annotated[list[BaseMessage], add_messages]

    # ── Supervisor routing ─────────────────────────────────────────────────
    route: Optional[str]                  # "rag_agent" | "hitl_agent" | None
    booking_retry_pending: Optional[bool] # deterministic retry signal

    # ── HITL collection fields ─────────────────────────────────────────────
    user_name: Optional[str]
    user_surname: Optional[str]
    user_car_number: Optional[str]
    reservation_space_id: Optional[str]
    reservation_start_time: Optional[str]   # ISO-8601 UTC
    reservation_end_time: Optional[str]     # ISO-8601 UTC

    # ── HITL validation / availability / approval fields ───────────────────
    pending_reservation_id: Optional[str]
    available_alternatives: Optional[str]
    approval_decision: Optional[str]        # "approve" | "refuse"
    refusal_reason: Optional[str]
    collect_error: Optional[str]
