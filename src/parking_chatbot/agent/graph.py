"""LangGraph StateGraph for the parking chatbot.

Graph structure
---------------

    [intent_node] → [chatbot_node] ⇄ [tool_node]
                             ↓
                         (END / tools)

Routing logic
~~~~~~~~~~~~~
After ``chatbot_node`` runs, the ``_should_use_tools`` edge checks whether
the LLM emitted any tool-call messages:

* If yes  → route to ``tool_node`` (which runs the tool and appends results).
* If no   → route to ``END``.

After ``tool_node`` runs, always loop back to ``chatbot_node`` so the LLM
can see the tool results and formulate a final response.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from parking_chatbot.agent.nodes import chatbot_node, intent_node, tool_node
from parking_chatbot.agent.state import AgentState

# ---------------------------------------------------------------------------
# Edge condition
# ---------------------------------------------------------------------------


def _should_use_tools(state: AgentState) -> Literal["tools", "__end__"]:
    """Return ``"tools"`` if the last message contains tool calls, else ``END``."""
    messages = state.get("messages", [])
    if not messages:
        return END  # type: ignore[return-value]
    last = messages[-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph() -> CompiledStateGraph:
    """Build and compile the parking chatbot graph."""
    g = StateGraph(AgentState)

    # Nodes
    g.add_node("intent", intent_node)
    g.add_node("chatbot", chatbot_node)
    g.add_node("tools", tool_node)

    # Entry → intent classification → chatbot
    g.set_entry_point("intent")
    g.add_edge("intent", "chatbot")

    # Chatbot decides: call tools or end conversation turn
    g.add_conditional_edges(
        "chatbot",
        _should_use_tools,
        {"tools": "tools", END: END},
    )

    # After tools execute, return to chatbot for follow-up
    g.add_edge("tools", "chatbot")

    return g.compile()


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_graph() -> CompiledStateGraph:
    """Return a cached, compiled :class:`CompiledStateGraph`.

    The graph is built once per process.  Call ``get_graph.cache_clear()``
    in tests that need a fresh instance.
    """
    return build_graph()
