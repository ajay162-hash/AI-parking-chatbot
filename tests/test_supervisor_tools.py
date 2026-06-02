"""Unit tests for supervisor tools (M9).

Tests verify:
- Transfer tools are LangChain BaseTool instances with correct names
- Transfer tool return values contain the expected route marker strings
- MCP-backed tools are LangChain BaseTool instances
- All four MCP wrappers return strings (mocking underlying functions)
- SUPERVISOR_TOOLS list contains exactly the expected 6 tools
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import BaseTool

from parking_chatbot.supervisor.tools import (
    SUPERVISOR_TOOLS,
    check_availability,
    get_reservation_status,
    list_parking_spaces,
    search_parking_info,
    transfer_to_hitl_agent,
    transfer_to_rag_agent,
)


# ---------------------------------------------------------------------------
# Transfer tools — structure
# ---------------------------------------------------------------------------


def test_transfer_to_rag_agent_is_langchain_tool():
    """transfer_to_rag_agent is a LangChain BaseTool."""
    assert isinstance(transfer_to_rag_agent, BaseTool)


def test_transfer_to_hitl_agent_is_langchain_tool():
    """transfer_to_hitl_agent is a LangChain BaseTool."""
    assert isinstance(transfer_to_hitl_agent, BaseTool)


def test_transfer_to_rag_agent_tool_name():
    """transfer_to_rag_agent has the correct tool name seen by the LLM."""
    assert transfer_to_rag_agent.name == "transfer_to_rag_agent"


def test_transfer_to_hitl_agent_tool_name():
    """transfer_to_hitl_agent has the correct tool name seen by the LLM."""
    assert transfer_to_hitl_agent.name == "transfer_to_hitl_agent"


def test_transfer_tools_have_non_empty_descriptions():
    """Both transfer tools have non-empty descriptions for LLM tool selection."""
    assert transfer_to_rag_agent.description.strip()
    assert transfer_to_hitl_agent.description.strip()


# ---------------------------------------------------------------------------
# Transfer tools — return values
# ---------------------------------------------------------------------------


def test_transfer_to_rag_agent_return_value():
    """transfer_to_rag_agent.invoke() returns a marker string."""
    result = transfer_to_rag_agent.invoke({"reason": "user asked about hours"})
    assert "rag_agent" in result


def test_transfer_to_hitl_agent_return_value():
    """transfer_to_hitl_agent.invoke() returns a marker string."""
    result = transfer_to_hitl_agent.invoke({"reason": "user wants to book"})
    assert "hitl_agent" in result


# ---------------------------------------------------------------------------
# MCP-backed tools — structure
# ---------------------------------------------------------------------------


def test_search_parking_info_is_langchain_tool():
    """search_parking_info is a LangChain BaseTool (re-exported from agent.tools)."""
    assert isinstance(search_parking_info, BaseTool)


def test_check_availability_is_langchain_tool():
    """check_availability is a LangChain BaseTool (re-exported from agent.tools)."""
    assert isinstance(check_availability, BaseTool)


def test_get_reservation_status_is_langchain_tool():
    """get_reservation_status wrapper is a LangChain BaseTool."""
    assert isinstance(get_reservation_status, BaseTool)


def test_list_parking_spaces_is_langchain_tool():
    """list_parking_spaces wrapper is a LangChain BaseTool."""
    assert isinstance(list_parking_spaces, BaseTool)


# ---------------------------------------------------------------------------
# MCP-backed tools — coroutine wrappers return strings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_reservation_status_returns_string():
    """get_reservation_status wrapper returns a string (mocked DB)."""
    with patch(
        "parking_chatbot.supervisor.tools.get_reservation_status_tool",
        new=AsyncMock(return_value='{"reservation_id": "RES-001"}'),
    ):
        result = await get_reservation_status.ainvoke({"reservation_id": "RES-001"})
    assert isinstance(result, str)
    assert "RES-001" in result


@pytest.mark.asyncio
async def test_list_parking_spaces_returns_string():
    """list_parking_spaces wrapper returns a string (mocked DB)."""
    with patch(
        "parking_chatbot.supervisor.tools.list_parking_spaces_tool",
        new=AsyncMock(return_value='[{"space_id": "A-01"}]'),
    ):
        result = await list_parking_spaces.ainvoke({"status": None})
    assert isinstance(result, str)
    assert "A-01" in result


# ---------------------------------------------------------------------------
# SUPERVISOR_TOOLS list
# ---------------------------------------------------------------------------


def test_supervisor_tools_list_has_six_items():
    """SUPERVISOR_TOOLS contains exactly 6 tools."""
    assert len(SUPERVISOR_TOOLS) == 6


def test_supervisor_tools_list_contains_transfer_tools():
    """SUPERVISOR_TOOLS includes both transfer tools."""
    names = {t.name for t in SUPERVISOR_TOOLS}
    assert "transfer_to_rag_agent" in names
    assert "transfer_to_hitl_agent" in names


def test_supervisor_tools_list_contains_mcp_tools():
    """SUPERVISOR_TOOLS includes the four MCP-backed read-only tools."""
    names = {t.name for t in SUPERVISOR_TOOLS}
    assert "search_parking_info" in names
    assert "check_availability" in names
    assert "get_reservation_status" in names
    assert "list_parking_spaces" in names


def test_supervisor_tools_list_all_are_langchain_tools():
    """Every entry in SUPERVISOR_TOOLS is a LangChain BaseTool."""
    for tool in SUPERVISOR_TOOLS:
        assert isinstance(tool, BaseTool), f"{tool!r} is not a BaseTool"
