"""In-memory session store for LangGraph supervisor sessions.

Each session owns:
- A unique ``thread_id`` (used as the LangGraph config key)
- A ``MemorySaver`` checkpointer (isolated per session)
- A compiled supervisor graph bound to that checkpointer
- An optional ``pending_approval`` payload surfaced by the last interrupt

Thread-safety: all mutations are guarded by ``asyncio.Lock``.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Optional

from fastapi import HTTPException
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

# parking_chatbot is imported lazily inside create_session() so that
# the sys.path manipulation in api/main.py always runs first.


@dataclass
class SessionData:
    """All mutable state associated with one chat session."""

    thread_id: str
    checkpointer: MemorySaver
    graph: CompiledStateGraph
    pending_approval: Optional[dict] = field(default=None)


class SessionStore:
    """Thread-safe in-memory store mapping session_id → SessionData."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionData] = {}
        self._lock = asyncio.Lock()

    async def create_session(self) -> tuple[str, SessionData]:
        """Build a fresh supervisor graph + checkpointer and register the session.

        Returns
        -------
        tuple[str, SessionData]
            ``(session_id, session)`` — ``session_id`` is the opaque key the
            client must echo back in subsequent requests.
        """
        # Local import: by the time this coroutine runs, main.py has already
        # inserted src/ onto sys.path.
        from parking_chatbot.supervisor.graph import build_supervisor_graph  # noqa: PLC0415

        session_id = str(uuid.uuid4())
        thread_id = str(uuid.uuid4())
        checkpointer = MemorySaver()
        graph = build_supervisor_graph(checkpointer=checkpointer)

        session = SessionData(
            thread_id=thread_id,
            checkpointer=checkpointer,
            graph=graph,
        )
        async with self._lock:
            self._sessions[session_id] = session

        return session_id, session

    async def get_session(self, session_id: str) -> SessionData:
        """Look up an existing session.

        Raises
        ------
        HTTPException(404)
            If ``session_id`` is not found.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session '{session_id}' not found. Start a new session by omitting session_id.",
            )
        return session
