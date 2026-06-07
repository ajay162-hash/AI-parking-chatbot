"""Pydantic schemas for the ParkBot API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming chat message from the frontend."""

    message: str = Field(..., min_length=1, max_length=4096)
    session_id: Optional[str] = Field(None, description="Omit to start a new session")


class ChatResponse(BaseModel):
    """Unified response envelope returned by POST /api/chat."""

    type: Literal["message", "approval_required", "error"]
    content: Optional[str] = None
    route: Optional[str] = None
    approval_payload: Optional[dict] = None
    session_id: str


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval/refusal for a pending reservation."""

    session_id: str
    decision: Literal["approve", "refuse"]
    reason: Optional[str] = Field(None, description="Optional reason, used on refusal")


class ApprovalResponse(BaseModel):
    """Result of an approval/refusal action."""

    type: str
    content: str
    booking_id: Optional[str] = None
