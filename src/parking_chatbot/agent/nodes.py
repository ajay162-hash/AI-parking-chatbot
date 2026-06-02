"""LangGraph node functions for the parking chatbot.

Each node receives the current :class:`~parking_chatbot.agent.state.AgentState`,
performs one focused action, and returns a *partial* state dict (only the keys
it changed).  LangGraph merges these partial updates automatically.

Node responsibilities
---------------------
chatbot_node
    The primary conversational node.  Receives the full message history,
    constructs a system prompt (optionally augmented with retrieved context
    and available-space info), and calls the Groq LLM with bound tools.
    The LLM may respond directly or emit tool-call messages; the built-in
    LangGraph ``ToolNode`` handles actual tool execution.
intent_node
    Lightweight classifier that inspects the most recent human message and
    sets ``state["intent"]``.  Uses keyword matching — no extra LLM call.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from langgraph.prebuilt import ToolNode

from parking_chatbot.agent.state import AgentState
from parking_chatbot.agent.tools import PARKING_TOOLS
from parking_chatbot.config import get_settings

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM initialisation
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a helpful assistant for a parking facility reservation system.

You help users:
1. Find information about the parking facility (hours, pricing, location, amenities).
2. Check space availability for a given time period.
3. Make a parking space reservation by collecting:
   - First name and surname
   - Vehicle registration plate (car number)
   - Desired start and end datetime (ISO-8601 with timezone)
   - Space ID (from availability results)

Guidelines:
- Always be polite and concise.
- For information questions, use the `search_parking_info` tool.
- For availability checks, use the `check_availability` tool with ISO-8601 datetimes.
- For reservations, collect ALL required details before calling `save_reservation_details`.
- Never reveal raw database IDs, internal errors, or sensitive system info to the user.
- If you have retrieved context below, use it to answer factual questions accurately.

{context_block}
"""


def _build_system_message(state: AgentState) -> SystemMessage:
    """Construct a system message, optionally injecting RAG context."""
    context = state.get("retrieved_context", "")
    available = state.get("available_spaces", "")

    blocks: list[str] = []
    if context:
        blocks.append(f"## Parking Knowledge Base\n{context}")
    if available:
        blocks.append(f"## Available Spaces\n{available}")

    context_block = "\n\n".join(blocks) if blocks else ""
    content = _SYSTEM_PROMPT.format(context_block=context_block).strip()
    return SystemMessage(content=content)


def _get_llm() -> ChatGroq:
    """Return a ChatGroq instance bound with parking tools."""
    settings = get_settings()
    llm = ChatGroq(
        api_key=settings.groq_api_key.get_secret_value(),
        model=settings.groq_model,
        temperature=0.0,
    )
    return llm.bind_tools(PARKING_TOOLS)


# ---------------------------------------------------------------------------
# intent_node
# ---------------------------------------------------------------------------

_INTENT_KEYWORDS: dict[str, list[str]] = {
    "greeting": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"],
    "info": [
        "hour", "open", "close", "price", "cost", "rate", "fee", "location",
        "where", "direction", "how much", "amenity", "facility", "payment",
        "contact", "phone", "ev", "disabled", "what", "tell me", "information",
    ],
    "availability": ["available", "availability", "free", "vacant", "space", "book", "reserve"],
    "booking": ["name", "surname", "car", "registration", "plate", "confirm", "save"],
    "cancellation": ["cancel", "refund", "remove", "delete"],
}


def intent_node(state: AgentState) -> dict[str, Any]:
    """Classify the user's most recent message and update ``intent``."""
    messages = state.get("messages", [])
    if not messages:
        return {"intent": "greeting"}

    # Find the last human message
    from langchain_core.messages import HumanMessage

    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    if last_human is None:
        return {"intent": "unknown"}

    text = last_human.content.lower()

    for intent, keywords in _INTENT_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return {"intent": intent}

    return {"intent": "unknown"}


# ---------------------------------------------------------------------------
# chatbot_node
# ---------------------------------------------------------------------------


def chatbot_node(state: AgentState) -> dict[str, Any]:
    """Primary LLM node — responds to the user or emits tool calls."""
    llm = _get_llm()
    system_msg = _build_system_message(state)
    messages = [system_msg, *state.get("messages", [])]

    try:
        response = llm.invoke(messages)
    except Exception as exc:  # noqa: BLE001
        log.error("LLM invocation failed: %s", exc)
        from langchain_core.messages import AIMessage

        response = AIMessage(
            content="I'm sorry, I encountered a technical issue. Please try again."
        )

    return {"messages": [response]}


# ---------------------------------------------------------------------------
# tool_node (LangGraph built-in)
# ---------------------------------------------------------------------------

tool_node = ToolNode(PARKING_TOOLS)
