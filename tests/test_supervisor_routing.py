"""Unit tests for supervisor routing logic (M10).

All tests use a mocked LLM — zero live Groq calls.  The LLM is patched via
``patch("parking_chatbot.supervisor.nodes._get_llm")`` following the same
pattern used in ``test_hitl_graph.py``.

Strategy
--------
* Build an AIMessage that looks like the LLM called a specific tool.
* Patch ``_get_llm`` to return a mock whose ``ainvoke`` is an AsyncMock
  returning that pre-canned response.
* Call ``supervisor_node(state)`` directly and assert on the returned dict.
* For MCP tool paths, also patch the tool's ``ainvoke`` method.

What is being tested
--------------------
* Correct ``route`` value for each intent class.
* Messages accumulation (transfer case: one AIMessage added;
  MCP tool case: three messages added).
* Short-circuit fires WITHOUT calling the LLM mock.
* Closing-pass fires WITHOUT calling the LLM mock.
* Error handling: LLM raises → fallback AIMessage, route=None.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from parking_chatbot.supervisor.nodes import supervisor_node
from parking_chatbot.supervisor.state import SupervisorState


# ---------------------------------------------------------------------------
# Helper: build an AIMessage that looks like a specific tool call
# ---------------------------------------------------------------------------


def _tool_call_msg(tool_name: str, args: dict | None = None) -> AIMessage:
    """Return an AIMessage whose tool_calls list has one entry."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "name": tool_name,
                "args": args or {},
                "type": "tool_call",
            }
        ],
    )


def _plain_msg(content: str = "Here is the answer.") -> AIMessage:
    """Return an AIMessage with no tool calls."""
    return AIMessage(content=content, tool_calls=[])


def _mock_llm(*responses: AIMessage) -> MagicMock:
    """Return a mock LLM whose ainvoke returns responses in sequence."""
    m = MagicMock()
    m.ainvoke = AsyncMock(side_effect=list(responses))
    return m


# ---------------------------------------------------------------------------
# Path 1: booking_retry_pending short-circuit (no LLM call)
# ---------------------------------------------------------------------------


async def test_short_circuit_routes_to_hitl_without_llm():
    """booking_retry_pending=True routes to hitl_agent without calling LLM."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="try again")],
        "booking_retry_pending": True,
    }
    with patch("parking_chatbot.supervisor.nodes._get_llm") as mock_get_llm:
        result = await supervisor_node(state)

    assert result["route"] == "hitl_agent"
    assert result["booking_retry_pending"] is False
    mock_get_llm.assert_not_called()  # LLM must NOT be invoked


async def test_short_circuit_clears_flag():
    """booking_retry_pending flag is set to False in the returned state."""
    state: SupervisorState = {"messages": [], "booking_retry_pending": True}
    with patch("parking_chatbot.supervisor.nodes._get_llm"):
        result = await supervisor_node(state)
    assert result["booking_retry_pending"] is False


# ---------------------------------------------------------------------------
# Path 2: closing pass after sub-agent (no LLM call)
# ---------------------------------------------------------------------------


async def test_closing_pass_after_rag_agent():
    """When route='rag_agent' on entry, supervisor resets to None (→ END)."""
    state: SupervisorState = {
        "messages": [AIMessage(content="The hours are 6am–11pm.")],
        "route": "rag_agent",
    }
    with patch("parking_chatbot.supervisor.nodes._get_llm") as mock_get_llm:
        result = await supervisor_node(state)

    assert result["route"] is None
    mock_get_llm.assert_not_called()


async def test_closing_pass_after_hitl_agent():
    """When route='hitl_agent' on entry, supervisor resets to None (→ END)."""
    state: SupervisorState = {
        "messages": [AIMessage(content="Your reservation is pending approval.")],
        "route": "hitl_agent",
    }
    with patch("parking_chatbot.supervisor.nodes._get_llm") as mock_get_llm:
        result = await supervisor_node(state)

    assert result["route"] is None
    mock_get_llm.assert_not_called()


# ---------------------------------------------------------------------------
# Path 3a: LLM calls transfer_to_rag_agent
# ---------------------------------------------------------------------------


async def test_info_question_routes_to_rag_agent():
    """LLM calls transfer_to_rag_agent → route='rag_agent'."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="What are the parking hours?")]
    }
    llm_response = _tool_call_msg("transfer_to_rag_agent", {"reason": "hours question"})
    mock_llm = _mock_llm(llm_response)

    with patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm):
        result = await supervisor_node(state)

    assert result["route"] == "rag_agent"
    assert len(result["messages"]) == 2
    assert result["messages"][0] is llm_response
    assert isinstance(result["messages"][1], ToolMessage)
    assert result["messages"][1].name == "transfer_to_rag_agent"


async def test_faq_question_routes_to_rag_agent():
    """Policy/FAQ questions route to rag_agent."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="Do you have EV charging?")]
    }
    llm_response = _tool_call_msg("transfer_to_rag_agent", {"reason": "facility FAQ"})
    mock_llm = _mock_llm(llm_response)

    with patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm):
        result = await supervisor_node(state)

    assert result["route"] == "rag_agent"


# ---------------------------------------------------------------------------
# Path 3b: LLM calls transfer_to_hitl_agent
# ---------------------------------------------------------------------------


async def test_booking_intent_routes_to_hitl_agent():
    """LLM calls transfer_to_hitl_agent → route='hitl_agent'."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="I want to book a parking space")]
    }
    llm_response = _tool_call_msg(
        "transfer_to_hitl_agent", {"reason": "user wants to book"}
    )
    mock_llm = _mock_llm(llm_response)

    with patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm):
        result = await supervisor_node(state)

    assert result["route"] == "hitl_agent"
    assert len(result["messages"]) == 2
    assert result["messages"][0] is llm_response
    assert isinstance(result["messages"][1], ToolMessage)
    assert result["messages"][1].name == "transfer_to_hitl_agent"


async def test_reserve_intent_routes_to_hitl_agent():
    """'Reserve a space' routes to hitl_agent."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="Reserve space A1 for tomorrow")]
    }
    llm_response = _tool_call_msg(
        "transfer_to_hitl_agent", {"reason": "reservation request"}
    )
    mock_llm = _mock_llm(llm_response)

    with patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm):
        result = await supervisor_node(state)

    assert result["route"] == "hitl_agent"


# ---------------------------------------------------------------------------
# Path 3c: LLM calls an MCP tool (check_availability)
# ---------------------------------------------------------------------------


async def test_availability_check_uses_mcp_tool_directly():
    """LLM calls check_availability → tool executed → synthesis reply → route=None."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="Check availability for tomorrow 9am–5pm")]
    }

    tool_call_id = "call_abc123"
    first_response = AIMessage(
        content="",
        tool_calls=[
            {
                "id": tool_call_id,
                "name": "check_availability",
                "args": {
                    "start_time": "2026-06-04T09:00:00+00:00",
                    "end_time": "2026-06-04T17:00:00+00:00",
                },
                "type": "tool_call",
            }
        ],
    )
    synthesis_response = _plain_msg("Space A-01 and B-03 are available tomorrow.")

    mock_llm = _mock_llm(first_response, synthesis_response)

    # Mock the tool via _TOOL_MAP so ainvoke is a proper AsyncMock
    mock_tool = MagicMock()
    mock_tool.ainvoke = AsyncMock(return_value='[{"space_id": "A-01"}, {"space_id": "B-03"}]')

    with (
        patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm),
        patch.dict(
            "parking_chatbot.supervisor.nodes._TOOL_MAP",
            {"check_availability": mock_tool},
        ),
    ):
        result = await supervisor_node(state)

    assert result["route"] is None
    # Should have three messages: AIMessage (tool call) + ToolMessage + final AIMessage
    assert len(result["messages"]) == 3
    assert isinstance(result["messages"][0], AIMessage)
    assert isinstance(result["messages"][1], ToolMessage)
    assert isinstance(result["messages"][2], AIMessage)
    assert result["messages"][1].name == "check_availability"


async def test_mcp_tool_result_appears_in_final_message():
    """The synthesis AIMessage content comes from the second LLM call."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="List available spaces")]
    }
    tool_call_id = "call_xyz"
    first_response = AIMessage(
        content="",
        tool_calls=[
            {
                "id": tool_call_id,
                "name": "list_parking_spaces",
                "args": {"status": "AVAILABLE"},
                "type": "tool_call",
            }
        ],
    )
    synthesis = _plain_msg("There are 3 available spaces: A-01, A-02, B-01.")
    mock_llm = _mock_llm(first_response, synthesis)

    mock_tool = MagicMock()
    mock_tool.ainvoke = AsyncMock(
        return_value='[{"space_id":"A-01"},{"space_id":"A-02"},{"space_id":"B-01"}]'
    )

    with (
        patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm),
        patch.dict(
            "parking_chatbot.supervisor.nodes._TOOL_MAP",
            {"list_parking_spaces": mock_tool},
        ),
    ):
        result = await supervisor_node(state)

    final_msg = result["messages"][-1]
    assert "A-01" in final_msg.content or "spaces" in final_msg.content.lower()


# ---------------------------------------------------------------------------
# Path 3d: direct LLM reply (no tool call)
# ---------------------------------------------------------------------------


async def test_direct_llm_reply_no_tool_call():
    """LLM responds without a tool call → route=None, message added."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="Hello")]
    }
    direct_reply = _plain_msg("Hello! How can I help you with parking today?")
    mock_llm = _mock_llm(direct_reply)

    with patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm):
        result = await supervisor_node(state)

    assert result["route"] is None
    assert result["messages"] == [direct_reply]


# ---------------------------------------------------------------------------
# Error handling: LLM raises an exception
# ---------------------------------------------------------------------------


async def test_llm_exception_returns_fallback_message():
    """LLM raises RuntimeError → fallback AIMessage returned, route=None."""
    state: SupervisorState = {
        "messages": [HumanMessage(content="What are the fees?")]
    }
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=RuntimeError("Groq timeout"))

    with patch("parking_chatbot.supervisor.nodes._get_llm", return_value=mock_llm):
        result = await supervisor_node(state)

    assert result["route"] is None
    assert result["messages"]
    assert isinstance(result["messages"][0], AIMessage)
    assert "technical issue" in result["messages"][0].content.lower()


# ---------------------------------------------------------------------------
# Graph topology: build_supervisor_graph
# ---------------------------------------------------------------------------


def test_build_supervisor_graph_compiles():
    """build_supervisor_graph() returns a compiled graph without error."""
    from parking_chatbot.supervisor.graph import build_supervisor_graph

    graph = build_supervisor_graph()
    assert graph is not None


def test_supervisor_graph_has_expected_nodes():
    """Compiled graph includes supervisor, rag_agent, hitl_agent nodes."""
    from parking_chatbot.supervisor.graph import build_supervisor_graph

    graph = build_supervisor_graph()
    node_names = set(graph.nodes.keys())
    assert "supervisor" in node_names
    assert "rag_agent" in node_names
    assert "hitl_agent" in node_names


def test_after_supervisor_routes_to_rag_agent():
    """_after_supervisor returns 'rag_agent' when state['route']=='rag_agent'."""
    from parking_chatbot.supervisor.graph import _after_supervisor

    state: SupervisorState = {"route": "rag_agent"}
    assert _after_supervisor(state) == "rag_agent"


def test_after_supervisor_routes_to_hitl_agent():
    """_after_supervisor returns 'hitl_agent' when state['route']=='hitl_agent'."""
    from parking_chatbot.supervisor.graph import _after_supervisor

    state: SupervisorState = {"route": "hitl_agent"}
    assert _after_supervisor(state) == "hitl_agent"


def test_after_supervisor_routes_to_end_when_none():
    """_after_supervisor returns END when state['route'] is None."""
    from langgraph.graph import END

    from parking_chatbot.supervisor.graph import _after_supervisor

    state: SupervisorState = {"route": None}
    assert _after_supervisor(state) == END
