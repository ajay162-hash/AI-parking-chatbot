"""Supervisor node for the multi-agent parking chatbot.

Routing contract (Option B — conditional edge)
----------------------------------------------
``supervisor_node`` sets ``state["route"]`` in its return dict.  The
conditional edge ``_after_supervisor`` in ``graph.py`` reads this value:

* ``"rag_agent"``  → delegate to the RAG information sub-graph
* ``"hitl_agent"`` → delegate to the HITL booking sub-graph
* ``None``         → ``END`` (supervisor already composed a final reply
                     directly, e.g. via an MCP tool call)

Three execution paths inside ``supervisor_node``
-------------------------------------------------
1. **Closing pass** (no LLM call):
   ``route`` is still set to ``"rag_agent"`` or ``"hitl_agent"`` from the
   previous supervisor turn — meaning we just returned from a sub-agent.
   Reset ``route=None`` so the conditional edge routes to ``END``.  The
   sub-agent already produced a complete user-facing response; no synthesis
   LLM call is needed.  **This path is checked first** so that a refusal
   (which sets ``booking_retry_pending=True`` while ``route="hitl_agent"``
   is still in state) correctly terminates the turn and returns to the user
   before any retry logic fires.

2. **Short-circuit** (deterministic, no LLM call):
   ``booking_retry_pending=True`` on the user's *next* message after a
   refusal (``route`` is already ``None`` from the closing pass above).
   → ``route="hitl_agent"``, flag cleared.

3. **LLM routing** (live path):
   Bind ``SUPERVISOR_TOOLS`` to the ChatGroq LLM and call it once.

   * Transfer tool called → set ``route`` accordingly; add the AIMessage
     (tool-call form) to ``messages``.
   * MCP tool called → execute it with ``ainvoke``; feed result back to the
     LLM for a one-shot synthesis reply; add all three messages
     (AIMessage + ToolMessage + final AIMessage) to state; ``route=None``.
   * No tool call → direct LLM reply; ``route=None``.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from groq import RateLimitError as _GroqRateLimitError


def _extract_retry_after(error_text: str) -> str:
    """Return ' — retry in Xm Ys' if the Groq error includes a wait hint."""
    m = re.search(r"try again in ([\d]+m[\d.]+s)", error_text)
    return f" — retry in {m.group(1)}" if m else ""

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from parking_chatbot.config import get_settings
from parking_chatbot.supervisor.state import SupervisorState
from parking_chatbot.supervisor.tools import SUPERVISOR_TOOLS

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TRANSFER_TOOLS: frozenset[str] = frozenset(
    {"transfer_to_rag_agent", "transfer_to_hitl_agent"}
)

# Lookup by tool name for fast dispatch during MCP tool execution
_TOOL_MAP: dict[str, Any] = {t.name: t for t in SUPERVISOR_TOOLS}

_SYSTEM_PROMPT = """\
You are the routing supervisor for a parking reservation assistant.

Your job is to decide which action to take based on the user's message:

1. INFORMATION QUESTIONS (parking hours, pricing, location, policies, FAQs):
   → Call transfer_to_rag_agent(reason="...")

2. RESERVATION INTENT (book, reserve, make a booking, cancel, modify):
   → Call transfer_to_hitl_agent(reason="...")

3. SIMPLE LOOKUPS that need a direct DB answer in one turn:
   - "Is space X-01 available on [date]?" → call check_availability
   - "What is the status of reservation RES-001?" → call get_reservation_status
   - "List all available spaces" → call list_parking_spaces
   - Factual policy question → call search_parking_info

Rules:
- Always call exactly one tool. Do NOT answer conversationally without a tool.
- For any booking intent — even vague ("I'd like a space") — use transfer_to_hitl_agent.
- For multi-turn or complex information Q&A, use transfer_to_rag_agent.
- For simple single-turn lookups, use the appropriate MCP tool directly.
- Never expose internal IDs, stack traces, or database details to the user.
"""


# ---------------------------------------------------------------------------
# LLM factory (patched in tests)
# ---------------------------------------------------------------------------


def _get_llm() -> ChatGroq:
    """Return a ``ChatGroq`` instance with all supervisor tools bound."""
    settings = get_settings()
    llm = ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=0.0,
    )
    return llm.bind_tools(SUPERVISOR_TOOLS)


def _get_synthesis_llm() -> ChatGroq:
    """Return a plain ``ChatGroq`` instance with **no tools** bound.

    Used exclusively for the MCP synthesis step so the LLM can only generate
    a natural-language text reply and cannot accidentally call a transfer or
    MCP tool.
    """
    settings = get_settings()
    return ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=0.0,
    )


# ---------------------------------------------------------------------------
# Supervisor node
# ---------------------------------------------------------------------------


async def supervisor_node(state: SupervisorState) -> dict:
    """Route the conversation to the appropriate sub-agent or answer directly.

    See module docstring for the three execution paths.

    Parameters
    ----------
    state:
        Current :class:`SupervisorState`.

    Returns
    -------
    dict
        Partial state update containing at minimum ``"route"``.
    """
    # ── Path 1: closing pass — returning from a sub-agent ─────────────────
    # The sub-graph set route before running; it did not clear it.
    # Resetting to None here causes the conditional edge to route to END.
    # This check MUST come before the booking_retry_pending short-circuit:
    # after a refuse, both conditions are true (route="hitl_agent" AND
    # booking_retry_pending=True), and we must return to the user first so
    # they can explicitly request a retry before we re-enter HITL.
    if state.get("route") in {"rag_agent", "hitl_agent"}:
        return {"route": None}

    # ── Path 2: deterministic retry-after-refuse short-circuit ────────────
    # Fires on the user's *next* message after a refusal, once the closing
    # pass above has already cleared ``route`` to ``None``.
    if state.get("booking_retry_pending"):
        return {
            "route": "hitl_agent",
            "booking_retry_pending": False,
        }

    # ── Path 2.5: mid-booking short-circuit ───────────────────────────────
    # If a booking is already in progress (name collected but end-time or
    # approval not yet reached), route directly to HITL without an LLM call.
    # This avoids spending tokens on an obvious routing decision and prevents
    # rate-limit failures mid-conversation.
    _booking_started = bool(state.get("user_name"))
    _booking_done = bool(
        state.get("reservation_end_time") and state.get("pending_reservation_id")
    )
    if _booking_started and not _booking_done:
        log.debug("supervisor_node: mid-booking short-circuit -> hitl_agent")
        return {"route": "hitl_agent"}

    # ── Path 3: LLM-based tool-call routing ───────────────────────────────
    llm = _get_llm()
    system_msg = SystemMessage(content=_SYSTEM_PROMPT)
    messages = [system_msg, *state.get("messages", [])]

    # Diagnostic: log history size and last few message types before LLM call
    _history = state.get("messages", [])
    log.debug(
        "supervisor_node: calling LLM with %d history messages (system+%d)",
        1 + len(_history),
        len(_history),
    )
    for _i, _m in enumerate(_history[-8:], start=max(0, len(_history) - 8)):
        _tc = getattr(_m, "tool_calls", None) or []
        _tcid = getattr(_m, "tool_call_id", None)
        log.debug(
            "  supervisor history[%d] %s%s%s",
            _i,
            type(_m).__name__,
            f" tool_calls={[t['name'] for t in _tc]}" if _tc else "",
            f" tool_call_id={_tcid!r}" if _tcid else "",
        )

    # Invoke the LLM with up to 3 retries on rate-limit (429) errors,
    # using exponential back-off (1 s, 2 s, 4 s) between attempts.
    _MAX_RETRIES = 3
    response: AIMessage | None = None
    for _attempt in range(_MAX_RETRIES):
        try:
            response = await llm.ainvoke(messages)
            break
        except _GroqRateLimitError as exc:
            if _attempt < _MAX_RETRIES - 1:
                _wait = 2 ** _attempt  # 1 s, 2 s
                log.warning(
                    "Supervisor rate-limit hit; retrying in %ds (attempt %d/%d): %s",
                    _wait, _attempt + 1, _MAX_RETRIES, exc,
                )
                await asyncio.sleep(_wait)
            else:
                log.error("Supervisor LLM call failed after %d retries: %s",
                          _MAX_RETRIES, exc, exc_info=True)
                _wait_hint = _extract_retry_after(str(exc))
                fallback = AIMessage(
                    content=(
                        f"The service is temporarily at capacity (API quota limit reached){_wait_hint}. "
                        "Please wait a moment and try again."
                    )
                )
                return {"route": None, "messages": [fallback]}
        except Exception as exc:  # noqa: BLE001
            log.error("Supervisor LLM call failed: %s", exc, exc_info=True)
            fallback = AIMessage(
                content="I'm sorry, I encountered a technical issue. Please try again."
            )
            return {"route": None, "messages": [fallback]}

    # No tool call → direct conversational reply
    if not response.tool_calls:
        return {"route": None, "messages": [response]}

    tool_call = response.tool_calls[0]
    tool_name = tool_call["name"]

    # Transfer tool → delegate to sub-agent
    if tool_name in _TRANSFER_TOOLS:
        route = "rag_agent" if tool_name == "transfer_to_rag_agent" else "hitl_agent"
        # Do NOT add the supervisor's routing AIMessage or synthetic ToolMessage to
        # shared state.  Doing so inserts an extra AIMessage→ToolMessage block between
        # every pair of human messages, creating consecutive assistant turns that the
        # Groq API rejects with a 400 ("Tool use requires alternating human/assistant
        # messages") once the history reaches ~3 turns.  The transfer is purely an
        # internal routing decision; only user-facing content belongs in `messages`.
        return {"route": route}

    # MCP tool → execute and synthesise a final reply in this same turn
    tool = _TOOL_MAP.get(tool_name)
    if tool is None:
        log.error("Supervisor received unknown tool name: %s", tool_name)
        err_msg = AIMessage(content="I'm unable to process that request right now.")
        return {"route": None, "messages": [response, err_msg]}

    try:
        tool_result = await tool.ainvoke(tool_call["args"])
    except Exception as exc:  # noqa: BLE001
        log.error("MCP tool %s failed: %s", tool_name, exc)
        tool_result = f"Tool error: {exc}"

    tool_msg = ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call["id"],
        name=tool_name,
    )

    # Second LLM call: synthesise a natural-language reply from the tool result.
    # Use a plain LLM (no tools bound) so the synthesis step can only produce
    # a text response and cannot accidentally call transfer_to_hitl_agent or
    # any other routing/MCP tool.
    synthesis_llm = _get_synthesis_llm()
    messages_with_result = messages + [response, tool_msg]
    try:
        final_response = await synthesis_llm.ainvoke(messages_with_result)
    except Exception as exc:  # noqa: BLE001
        log.error("Supervisor synthesis LLM call failed: %s", exc)
        final_response = AIMessage(content=str(tool_result))

    return {"route": None, "messages": [response, tool_msg, final_response]}

