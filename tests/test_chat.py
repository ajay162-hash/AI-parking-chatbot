"""Tests for chat.py — the interactive CLI conversation loop."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from parking_chatbot.agent.graph import get_graph
from parking_chatbot.agent.state import initial_state
from parking_chatbot.chat import _EXIT_COMMANDS, run_chat
from parking_chatbot.guardrails.pii_filter import get_pii_filter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_caches():
    get_graph.cache_clear()
    get_pii_filter.cache_clear()
    yield
    get_graph.cache_clear()
    get_pii_filter.cache_clear()


def _make_graph_mock(reply: str = "Hello! I can help you."):
    """Return a mock graph whose invoke returns an AIMessage with *reply*."""
    mock_graph = MagicMock()
    state = initial_state()
    state["messages"] = [AIMessage(content=reply)]
    mock_graph.invoke.return_value = state
    return mock_graph


# ---------------------------------------------------------------------------
# Exit commands
# ---------------------------------------------------------------------------


def test_exit_commands_set():
    for cmd in ("quit", "exit", "bye", "q"):
        assert cmd in _EXIT_COMMANDS


def test_run_chat_exits_on_quit():
    outputs = []
    inputs = iter(["quit"])

    with patch("parking_chatbot.chat.get_graph", return_value=_make_graph_mock()):
        run_chat(input_fn=lambda _: next(inputs), output_fn=outputs.append)

    joined = "\n".join(str(o) for o in outputs)
    assert "Goodbye" in joined


def test_run_chat_exits_on_eof():
    """EOFError (Ctrl-D) should exit gracefully."""
    outputs = []

    def _eof_input(_prompt):
        raise EOFError

    with patch("parking_chatbot.chat.get_graph", return_value=_make_graph_mock()):
        run_chat(input_fn=_eof_input, output_fn=outputs.append)

    joined = "\n".join(str(o) for o in outputs)
    assert "Goodbye" in joined or len(outputs) >= 1  # banner at minimum


# ---------------------------------------------------------------------------
# Normal conversation turn
# ---------------------------------------------------------------------------


def test_run_chat_sends_message_to_graph():
    outputs = []
    inputs = iter(["What are the opening hours?", "quit"])
    mock_graph = _make_graph_mock("We are open 06:00 to 23:00.")

    with patch("parking_chatbot.chat.get_graph", return_value=mock_graph):
        run_chat(input_fn=lambda _: next(inputs), output_fn=outputs.append)

    mock_graph.invoke.assert_called_once()
    invoke_args = mock_graph.invoke.call_args[0][0]
    assert any(
        isinstance(m, HumanMessage) and "opening hours" in m.content
        for m in invoke_args.get("messages", [])
    )


def test_run_chat_prints_ai_reply():
    outputs = []
    inputs = iter(["hello", "quit"])

    with patch("parking_chatbot.chat.get_graph", return_value=_make_graph_mock("Hi there!")):
        run_chat(input_fn=lambda _: next(inputs), output_fn=outputs.append)

    joined = " ".join(str(o) for o in outputs)
    assert "Hi there!" in joined


def test_run_chat_skips_empty_input():
    """Empty lines should not invoke the graph."""
    outputs = []
    inputs = iter(["", "  ", "quit"])
    mock_graph = _make_graph_mock()

    with patch("parking_chatbot.chat.get_graph", return_value=mock_graph):
        run_chat(input_fn=lambda _: next(inputs), output_fn=outputs.append)

    mock_graph.invoke.assert_not_called()


# ---------------------------------------------------------------------------
# PII in chatbot output
# ---------------------------------------------------------------------------


def test_run_chat_redacts_pii_in_output():
    """PII in AI reply must be redacted before printing."""
    outputs = []
    inputs = iter(["contact info", "quit"])
    reply = "You can email admin@parking.com for help."

    with patch("parking_chatbot.chat.get_graph", return_value=_make_graph_mock(reply)):
        run_chat(input_fn=lambda _: next(inputs), output_fn=outputs.append)

    joined = " ".join(str(o) for o in outputs)
    assert "admin@parking.com" not in joined
    assert "[EMAIL]" in joined


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_run_chat_handles_graph_exception():
    outputs = []
    inputs = iter(["trigger error", "quit"])
    mock_graph = MagicMock()
    mock_graph.invoke.side_effect = RuntimeError("graph exploded")

    with patch("parking_chatbot.chat.get_graph", return_value=mock_graph):
        run_chat(input_fn=lambda _: next(inputs), output_fn=outputs.append)

    joined = " ".join(str(o) for o in outputs)
    assert "wrong" in joined.lower() or "error" in joined.lower()
