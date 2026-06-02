"""Supervisor node for the multi-agent parking chatbot.

M9 scope: deterministic ``booking_retry_pending`` short-circuit only.
Full LLM-based tool-call routing is added in M10 when
``supervisor/graph.py`` is assembled.

Routing contract (Option B — conditional edge)
----------------------------------------------
``supervisor_node`` sets ``state["route"]`` in its return dict.  A
conditional edge function in ``graph.py`` reads this value to choose the
next node:

* ``"rag_agent"``  → RAG information sub-graph
* ``"hitl_agent"`` → HITL booking sub-graph
* ``None``         → ``END`` (supervisor already composed a final reply
                     using MCP tools directly)

Short-circuit: retry after refuse
----------------------------------
If ``state["booking_retry_pending"]`` is ``True``, ``supervisor_node``
routes straight to HITL **without calling the LLM**.  This is a fully
deterministic mechanism — no keyword matching, no LLM judgement — that
replicates Stage 2's same-thread-ID retry behaviour through the supervisor
layer.  The flag is cleared (set to ``False``) in the same state update so
it never fires twice.
"""

from __future__ import annotations

from parking_chatbot.supervisor.state import SupervisorState


def supervisor_node(state: SupervisorState) -> dict:
    """Route the next step for the supervisor.

    Short-circuits to HITL when the previous booking was refused, otherwise
    defers to LLM-based tool-call routing (implemented in M10).

    Parameters
    ----------
    state:
        Current :class:`SupervisorState`.

    Returns
    -------
    dict
        Partial state update.  Always includes ``"route"``; clears
        ``"booking_retry_pending"`` when consumed.

    Raises
    ------
    NotImplementedError
        When the short-circuit does not apply and LLM routing has not yet
        been wired in (i.e. before M10).
    """
    # ── Deterministic short-circuit ────────────────────────────────────────
    # Detected when refused_node (HITL sub-graph) set booking_retry_pending=True
    # and that value was merged into the parent state.  Any message the user
    # sends after a refusal triggers this path — no LLM call needed.
    if state.get("booking_retry_pending"):
        return {
            "route": "hitl_agent",
            "booking_retry_pending": False,  # consume the signal; never re-fires
        }

    # ── LLM-based tool-call routing (M10) ──────────────────────────────────
    # Full implementation lives in supervisor/graph.py where the LLM, tools,
    # and graph topology are wired together.  Calling this node directly
    # before M10 is complete is not supported.
    raise NotImplementedError(
        "supervisor_node LLM routing is not implemented until M10. "
        "Access the complete graph via build_supervisor_graph() in "
        "parking_chatbot.supervisor.graph."
    )
