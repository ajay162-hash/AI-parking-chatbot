"""Tests for agent/nodes.py and agent/graph.py.

All LLM (Groq) calls are mocked — no API key or network required.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from parking_chatbot.agent.graph import _should_use_tools, build_graph, get_graph
from parking_chatbot.agent.nodes import _build_system_message, intent_node
from parking_chatbot.agent.state import AgentState, initial_state


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_graph_cache():
    get_graph.cache_clear()
    yield
    get_graph.cache_clear()


# ---------------------------------------------------------------------------
# intent_node
# ---------------------------------------------------------------------------


def test_intent_node_greeting():
    s = initial_state()
    s["messages"] = [HumanMessage(content="Hello!")]
    result = intent_node(s)
    assert result["intent"] == "greeting"


def test_intent_node_info():
    s = initial_state()
    s["messages"] = [HumanMessage(content="What are your opening hours?")]
    result = intent_node(s)
    assert result["intent"] == "info"


def test_intent_node_availability():
    s = initial_state()
    s["messages"] = [HumanMessage(content="Is there an available space tomorrow?")]
    result = intent_node(s)
    assert result["intent"] == "availability"


def test_intent_node_booking():
    s = initial_state()
    s["messages"] = [HumanMessage(content="My name is Alice and my car registration is AB12 CDE")]
    result = intent_node(s)
    assert result["intent"] == "booking"


def test_intent_node_cancellation():
    s = initial_state()
    s["messages"] = [HumanMessage(content="I want to cancel my reservation.")]
    result = intent_node(s)
    assert result["intent"] == "cancellation"


def test_intent_node_no_messages():
    s = initial_state()
    result = intent_node(s)
    assert result["intent"] == "greeting"


def test_intent_node_unknown_text():
    s = initial_state()
    s["messages"] = [HumanMessage(content="zzz random nonsense xyz")]
    result = intent_node(s)
    assert result["intent"] == "unknown"


# ---------------------------------------------------------------------------
# _build_system_message
# ---------------------------------------------------------------------------


def test_build_system_message_no_context():
    s = initial_state()
    msg = _build_system_message(s)
    assert "parking facility" in msg.content.lower()


def test_build_system_message_with_context():
    s = initial_state()
    s["retrieved_context"] = "[1] Hours\nOpen 06:00–23:00"
    msg = _build_system_message(s)
    assert "06:00" in msg.content


def test_build_system_message_with_available_spaces():
    s = initial_state()
    s["available_spaces"] = '[{"space_id": "A-01"}]'
    msg = _build_system_message(s)
    assert "A-01" in msg.content


# ---------------------------------------------------------------------------
# _should_use_tools edge condition
# ---------------------------------------------------------------------------


def test_should_use_tools_no_messages():
    s = initial_state()
    assert _should_use_tools(s) != "tools"


def test_should_use_tools_ai_with_tool_calls():
    s = initial_state()
    ai_msg = AIMessage(content="", tool_calls=[{"id": "1", "name": "search_parking_info", "args": {}}])
    s["messages"] = [ai_msg]
    assert _should_use_tools(s) == "tools"


def test_should_use_tools_ai_without_tool_calls():
    s = initial_state()
    ai_msg = AIMessage(content="The parking opens at 6am.")
    s["messages"] = [ai_msg]
    assert _should_use_tools(s) != "tools"


# ---------------------------------------------------------------------------
# build_graph / get_graph
# ---------------------------------------------------------------------------


def test_build_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_get_graph_returns_same_instance():
    g1 = get_graph()
    g2 = get_graph()
    assert g1 is g2


def test_graph_has_expected_nodes():
    graph = build_graph()
    node_names = set(graph.nodes.keys())
    assert "intent" in node_names
    assert "chatbot" in node_names
    assert "tools" in node_names


# ---------------------------------------------------------------------------
# chatbot_node (LLM mocked)
# ---------------------------------------------------------------------------


def test_chatbot_node_returns_messages():
    from parking_chatbot.agent.nodes import chatbot_node

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(content="Hello, I can help you!")

    with patch("parking_chatbot.agent.nodes._get_llm", return_value=mock_llm):
        s = initial_state()
        s["messages"] = [HumanMessage(content="Hi")]
        result = chatbot_node(s)

    assert "messages" in result
    assert result["messages"][0].content == "Hello, I can help you!"


def test_chatbot_node_handles_llm_error():
    from parking_chatbot.agent.nodes import chatbot_node

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = RuntimeError("API down")

    with patch("parking_chatbot.agent.nodes._get_llm", return_value=mock_llm):
        s = initial_state()
        s["messages"] = [HumanMessage(content="Hi")]
        result = chatbot_node(s)

    # Should return a graceful error message rather than raising
    assert "messages" in result
    assert len(result["messages"]) == 1
