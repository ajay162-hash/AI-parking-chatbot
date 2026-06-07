"""FastAPI server wrapping the LangGraph multi-agent parking chatbot.

Run from the project root:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import sys
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — MUST happen before any parking_chatbot imports anywhere in the
# process (session_store, graph_service, etc. all import lazily, but this
# module is always the entry point via uvicorn api.main:app).
# ---------------------------------------------------------------------------
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)8s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
# Silence noisy third-party loggers; keep ours at DEBUG.
for _noisy in ("httpx", "httpcore", "groq", "openai", "urllib3",
               "langchain", "langsmith", "watchfiles", "uvicorn.access"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
logging.getLogger("parking_chatbot").setLevel(logging.DEBUG)
logging.getLogger("api").setLevel(logging.DEBUG)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.chat import router as chat_router
from api.services.session_store import SessionStore

app = FastAPI(
    title="ParkBot API",
    description="Multi-agent parking reservation chatbot powered by LangGraph",
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# CORS — allow the Next.js dev server and production origin
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared application state
# ---------------------------------------------------------------------------
app.state.session_store = SessionStore()

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(chat_router)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/api/health", tags=["meta"])
async def health_check() -> dict:
    """Return service liveness status."""
    return {
        "status": "ok",
        "service": "ParkBot API",
        "version": "0.1.0",
    }


# ---------------------------------------------------------------------------
# Root redirect hint
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {"message": "ParkBot API — see /docs for endpoints"}

