"""Chat endpoints — POST /api/chat and POST /api/chat/approve."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from fastapi import APIRouter, Request
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langgraph.errors import GraphInterrupt
from sse_starlette.sse import EventSourceResponse

from api.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    ChatRequest,
    ChatResponse,
)
from api.services import graph_service

router = APIRouter(prefix="/api/chat", tags=["chat"])
log = logging.getLogger(__name__)


def _extract_interrupt_payload(graph, config: dict) -> dict | None:
    """Return the first interrupt payload found in the graph snapshot, or None."""
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):  # pragma: no branch
            return getattr(intr, "value", intr)
    return None


def _extract_last_ai_content(state_values: dict[str, Any]) -> str | None:
    """Return the text of the last non-tool-call AI message, or None."""
    messages = state_values.get("messages", [])
    last_ai = next(
        (
            m for m in reversed(messages)
            if isinstance(m, AIMessage)
            and m.content
            and not getattr(m, "tool_calls", None)
        ),
        None,
    )
    if last_ai is None:
        return None

    content = last_ai.content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict)
        ).strip() or None
    return str(content) or None


def _chunk_text(chunk: Any) -> str:
    """Normalize streaming chunks into plain text token output."""
    if isinstance(chunk, (AIMessage, AIMessageChunk)):
        content = chunk.content
    else:
        content = getattr(chunk, "content", None)

    if not content:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict)
        )
    return str(content)


@router.post("", response_model=ChatResponse, summary="Send a chat message")
async def post_chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Send a user message to the multi-agent supervisor.

    - If ``session_id`` is omitted, a new session is created automatically.
    - On a booking request the graph may pause for human approval; the
      response type will be ``"approval_required"`` in that case.
    """
    store = request.app.state.session_store

    if body.session_id:
        session = await store.get_session(body.session_id)
        session_id = body.session_id
    else:
        session_id, session = await store.create_session()

    log.debug(
        "POST /api/chat  session=%s  msg=%r",
        session_id,
        body.message[:60],
    )
    result = await graph_service.invoke_graph(session, body.message)
    log.debug(
        "POST /api/chat  session=%s  result_type=%s",
        session_id,
        result.get("type"),
    )

    return ChatResponse(
        type=result["type"],
        content=result.get("content"),
        route=result.get("route"),
        approval_payload=result.get("approval_payload"),
        session_id=session_id,
    )


@router.get("/stream", summary="Stream chat response via SSE")
async def stream_chat(
    request: Request,
    message: str,
    session_id: Optional[str] = None,
) -> EventSourceResponse:
    """Stream assistant output via Server-Sent Events.

    Event types emitted:
    - session: {"session_id": "..."}
    - token:   {"content": "..."}
    - approval:{...approval payload...}
    - done:    {"content": "...", "route": "..."}
    - error:   {"message": "..."}

    If LangGraph does not emit token chunks, this endpoint falls back to a
    non-stream invoke and emits a single done/approval event.
    """
    store = request.app.state.session_store

    if session_id:
        session = await store.get_session(session_id)
        sid = session_id
    else:
        sid, session = await store.create_session()

    config = {"configurable": {"thread_id": session.thread_id}}

    async def event_generator():
        # 1) Always send session context first.
        yield {
            "event": "session",
            "data": json.dumps({"session_id": sid}),
        }

        token_emitted = False
        streamed_text_parts: list[str] = []

        try:
            # 2) Try true token/message streaming first.
            try:
                async for streamed in session.graph.astream(
                    {"messages": [HumanMessage(content=message)]},
                    config,
                    stream_mode="messages",
                ):
                    # LangGraph stream tuples are typically (event/meta, chunk)
                    # but can vary by version; handle both shapes defensively.
                    chunk = streamed[1] if isinstance(streamed, tuple) and len(streamed) == 2 else streamed
                    token = _chunk_text(chunk)
                    if token:
                        token_emitted = True
                        streamed_text_parts.append(token)
                        yield {
                            "event": "token",
                            "data": json.dumps({"content": token}),
                        }
            except GraphInterrupt:
                # Interrupts are represented in snapshot.tasks; we inspect later.
                pass

            # 3) Check graph state after stream attempt.
            snapshot = session.graph.get_state(config)
            payload = _extract_interrupt_payload(session.graph, config)

            if payload is not None:
                session.pending_approval = payload
                yield {
                    "event": "approval",
                    "data": json.dumps(payload),
                }

            state_values = snapshot.values or {}
            full_text = _extract_last_ai_content(state_values) or ""
            route = state_values.get("route")

            # 4) Fallback path: if no token chunks were produced and no final
            # message surfaced from the stream state, use normal invoke.
            if not token_emitted and not full_text and payload is None:
                fallback = await graph_service.invoke_graph(session, message)
                if fallback.get("type") == "approval_required":
                    ap = fallback.get("approval_payload") or {}
                    yield {
                        "event": "approval",
                        "data": json.dumps(ap),
                    }
                    yield {
                        "event": "done",
                        "data": json.dumps({"content": "", "route": ""}),
                    }
                    return

                full_text = fallback.get("content") or ""
                route = fallback.get("route") or ""

            # If token stream happened but final state has no extracted message,
            # reconstruct content from streamed pieces for a consistent done event.
            if token_emitted and not full_text:
                full_text = "".join(streamed_text_parts)

            # 5) Final completion event.
            yield {
                "event": "done",
                "data": json.dumps({"content": full_text, "route": route or ""}),
            }
        except Exception as exc:  # noqa: BLE001
            yield {
                "event": "error",
                "data": json.dumps({"message": str(exc)}),
            }

    return EventSourceResponse(event_generator())


@router.post(
    "/approve",
    response_model=ApprovalResponse,
    summary="Approve or refuse a pending reservation",
)
async def post_approve(body: ApprovalRequest, request: Request) -> ApprovalResponse:
    """Resume the graph after a human-in-the-loop interrupt.

    The ``session_id`` must match an existing session that is currently
    paused at an approval interrupt.
    """
    store = request.app.state.session_store
    session = await store.get_session(body.session_id)

    result = await graph_service.resume_graph(
        session,
        decision=body.decision,
        reason=body.reason or "",
    )

    return ApprovalResponse(
        type=result.get("type", "message"),
        content=result.get("content", ""),
        booking_id=result.get("booking_id"),
    )
