"""Integration tests for supervisor → sub-agent flows (M10).

Strategy
--------
* Real compiled supervisor graph with MemorySaver checkpointer.
* Real RAG retrieval and SQLite (no LLM for these).
* LLM is mocked via ``patch("parking_chatbot.supervisor.nodes._get_llm")``.
* Each test uses a unique ``thread_id`` to guarantee isolated checkpointer state.

Tests
-----
SUPERVISOR GRAPH TOPOLOGY
    Verify node names and that _after_supervisor edge function routes correctly.

RAG HANDOFF
    Supervisor LLM responds with transfer_to_rag_agent → rag_agent sub-graph
    runs (with its own mocked LLM) → returns messages to supervisor → supervisor
    closing pass → END.  Final state messages contain the RAG agent's reply.

MCP TOOL DIRECT ANSWER
    Supervisor LLM responds with check_availability tool call → tool executes
    against real SQLite → synthesis LLM call → final message contains space info.

MULTI-TURN CONVERSATION
    Two sequential invocations on the same thread: first routes to RAG agent,
    second routes directly via MCP tool.  State accumulates messages correctly.
"""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import ParkingSpace, SpaceStatus, SpaceType
from parking_chatbot.supervisor.graph import _after_supervisor, build_supervisor_graph
from parking_chatbot.supervisor.state import SupervisorState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_START = "2026-09-01T10:00:00+00:00"
_END = "2026-09-01T12:00:00+00:00"


def _cfg(thread_id: str | None = None) -> dict:
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


def _transfer_msg(tool_name: str, reason: str = "routing") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "name": tool_name,
                "args": {"reason": reason},
                "type": "tool_call",
            }
        ],
    )


def _plain_msg(content: str) -> AIMessage:
    return AIMessage(content=content, tool_calls=[])


def _mock_supervisor_llm(*responses: AIMessage) -> MagicMock:
    m = MagicMock()
    m.ainvoke = AsyncMock(side_effect=list(responses))
    return m


def _seed_db(db: ParkingDB, *spaces: ParkingSpace) -> None:
    asyncio.run(db.init_schema())
    for sp in spaces:
        asyncio.run(db.add_parking_space(sp))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def supervisor_env(tmp_path, monkeypatch):
    """Supervisor graph + isolated SQLite DB seeded with one AVAILABLE space."""
    db_path = tmp_path / "sv.db"
    monkeypatch.setenv("SQLITE_PATH", str(db_path))

    db = ParkingDB(db_path)
    _seed_db(
        db,
        ParkingSpace(
            space_id="SV-01",
            zone="S",
            space_type=SpaceType.STANDARD,
            status=SpaceStatus.AVAILABLE,
            price_per_hour=3.0,
        ),
    )

    checkpointer = MemorySaver()
    graph = build_supervisor_graph(checkpointer=checkpointer)
    return graph, db


# ---------------------------------------------------------------------------
# Supervisor graph topology
# ---------------------------------------------------------------------------


class TestSupervisorGraphTopology:
    def test_graph_has_all_three_nodes(self, supervisor_env):
        graph, _ = supervisor_env
        node_names = set(graph.nodes.keys())
        assert "supervisor" in node_names
        assert "rag_agent" in node_names
        assert "hitl_agent" in node_names

    def test_after_supervisor_to_rag(self):
        assert _after_supervisor({"route": "rag_agent"}) == "rag_agent"

    def test_after_supervisor_to_hitl(self):
        assert _after_supervisor({"route": "hitl_agent"}) == "hitl_agent"

    def test_after_supervisor_to_end(self):
        from langgraph.graph import END

        assert _after_supervisor({"route": None}) == END

    def test_after_supervisor_to_end_missing_route(self):
        from langgraph.graph import END

        assert _after_supervisor({}) == END  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# RAG agent handoff
# ---------------------------------------------------------------------------


class TestRagHandoff:
    async def test_supervisor_routes_to_rag_agent_and_returns(self, supervisor_env):
        """Supervisor routes to RAG agent; final state has messages from RAG."""
        graph, _ = supervisor_env
        cfg = _cfg()

        # Supervisor LLM calls transfer_to_rag_agent
        supervisor_llm = _mock_supervisor_llm(
            _transfer_msg("transfer_to_rag_agent", "information question")
        )
        # RAG agent's internal LLM (chatbot_node) returns a direct reply
        rag_reply = _plain_msg("Parking is open Mon–Sun 06:00–23:00.")
        mock_rag_llm = MagicMock()
        mock_rag_llm.invoke.return_value = rag_reply

        with (
            patch(
                "parking_chatbot.supervisor.nodes._get_llm",
                return_value=supervisor_llm,
            ),
            patch(
                "parking_chatbot.agent.nodes._get_llm",
                return_value=mock_rag_llm,
            ),
        ):
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="What are the parking hours?")]},
                cfg,
            )

        messages = result["messages"]
        # Should have: HumanMessage + (transfer AIMessage) + RAG AIMessage
        assert any(isinstance(m, AIMessage) for m in messages)
        ai_contents = [m.content for m in messages if isinstance(m, AIMessage) and m.content]
        assert any("06:00" in c or "Mon" in c or "open" in c.lower() for c in ai_contents)

    async def test_route_is_none_after_rag_completes(self, supervisor_env):
        """state['route'] is None after RAG handoff + closing pass."""
        graph, _ = supervisor_env
        cfg = _cfg()

        supervisor_llm = _mock_supervisor_llm(
            _transfer_msg("transfer_to_rag_agent")
        )
        rag_reply = _plain_msg("We are open every day.")
        mock_rag_llm = MagicMock()
        mock_rag_llm.invoke.return_value = rag_reply

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=supervisor_llm),
            patch(
                "parking_chatbot.agent.nodes._get_llm",
                return_value=mock_rag_llm,
            ),
        ):
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="Are you open weekends?")]},
                cfg,
            )

        assert result.get("route") is None


# ---------------------------------------------------------------------------
# MCP tool direct answer
# ---------------------------------------------------------------------------


class TestMcpToolDirect:
    async def test_availability_check_via_supervisor(self, supervisor_env):
        """Supervisor calls check_availability; final message contains space info."""
        graph, _ = supervisor_env
        cfg = _cfg()

        tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
        first_llm_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": tool_call_id,
                    "name": "check_availability",
                    "args": {"start_time": _START, "end_time": _END},
                    "type": "tool_call",
                }
            ],
        )
        synthesis = _plain_msg("Space SV-01 is available for your requested time.")
        supervisor_llm = _mock_supervisor_llm(first_llm_response, synthesis)
        synthesis_llm = MagicMock()
        synthesis_llm.ainvoke = AsyncMock(
            return_value=_plain_msg("Space SV-01 is available for your requested time.")
        )

        with patch(
            "parking_chatbot.supervisor.nodes._get_llm", return_value=supervisor_llm
        ), patch(
            "parking_chatbot.supervisor.nodes._get_synthesis_llm",
            return_value=synthesis_llm,
        ):
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="Any spaces free tomorrow?")]},
                cfg,
            )

        messages = result["messages"]
        ai_contents = [m.content for m in messages if isinstance(m, AIMessage) and m.content]
        assert any("SV-01" in c or "available" in c.lower() for c in ai_contents)

    async def test_route_is_none_after_mcp_tool(self, supervisor_env):
        """MCP tool path leaves route=None in final state."""
        graph, _ = supervisor_env
        cfg = _cfg()

        tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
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
        synthesis = _plain_msg("SV-01 is the only space currently available.")
        supervisor_llm = _mock_supervisor_llm(first_response, synthesis)

        with patch(
            "parking_chatbot.supervisor.nodes._get_llm", return_value=supervisor_llm
        ):
            result = await graph.ainvoke(
                {"messages": [HumanMessage(content="List available spaces")]},
                cfg,
            )

        assert result.get("route") is None


# ---------------------------------------------------------------------------
# Multi-turn conversation on same thread
# ---------------------------------------------------------------------------


class TestMultiTurn:
    async def test_messages_accumulate_across_turns(self, supervisor_env):
        """Two turns on same thread produce cumulative message history."""
        graph, _ = supervisor_env
        cfg = _cfg()

        # Turn 1: info question → RAG
        supervisor_llm_t1 = _mock_supervisor_llm(
            _transfer_msg("transfer_to_rag_agent")
        )
        rag_reply = _plain_msg("Pricing is £2.50 per hour.")
        mock_rag_llm = MagicMock()
        mock_rag_llm.invoke.return_value = rag_reply

        with (
            patch("parking_chatbot.supervisor.nodes._get_llm", return_value=supervisor_llm_t1),
            patch(
                "parking_chatbot.agent.nodes._get_llm",
                return_value=mock_rag_llm,
            ),
        ):
            await graph.ainvoke(
                {"messages": [HumanMessage(content="How much does it cost?")]},
                cfg,
            )

        # Turn 2: availability check via MCP tool
        tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
        first_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": tool_call_id,
                    "name": "check_availability",
                    "args": {"start_time": _START, "end_time": _END},
                    "type": "tool_call",
                }
            ],
        )
        synthesis = _plain_msg("SV-01 is available.")
        supervisor_llm_t2 = _mock_supervisor_llm(first_response, synthesis)

        with patch(
            "parking_chatbot.supervisor.nodes._get_llm", return_value=supervisor_llm_t2
        ):
            result2 = await graph.ainvoke(
                {"messages": [HumanMessage(content="Is SV-01 free tomorrow?")]},
                cfg,
            )

        # Both turns' messages should be in final state
        messages = result2["messages"]
        human_msgs = [m for m in messages if isinstance(m, HumanMessage)]
        assert len(human_msgs) == 2  # both user turns accumulated
