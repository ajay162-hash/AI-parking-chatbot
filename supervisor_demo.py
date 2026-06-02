"""Multi-agent supervisor demo — live end-to-end verification of Stage 4.

Usage
-----
Run from the project root with the virtual environment activated::

    python supervisor_demo.py [--path info|lookup|approve|refuse_then_retry]

Each path demonstrates one of the supervisor's routing capabilities using
the real Groq LLM.  Token usage is kept minimal: packed messages, no
multi-turn collection loops.

Paths
-----
``info``  (default)
    "What are the parking hours?" → supervisor → RAG agent → response.
    ~1 LLM call (supervisor routes to RAG; RAG answers with vector search).

``lookup``
    "List all available parking spaces" → supervisor → MCP tool directly →
    synthesised response.  No sub-agent spawned.
    ~2 LLM calls (supervisor call + synthesis call).

``approve``
    "I want to book SV-D1 from <future> to <future>" → supervisor → HITL
    → interrupt → auto-approve → DB confirmation.
    ~1 LLM call for collection (fields packed into user message); 0 for
    approval path (deterministic nodes only).

``refuse_then_retry``
    Same booking intent, but refuse first → user sends follow-up →
    supervisor SHORT-CIRCUITS (no LLM) → HITL reaches interrupt again →
    auto-approve.  Demonstrates the ``booking_retry_pending`` mechanism.

Token budget (all 4 paths combined)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* info:            1 supervisor call + 1 RAG call     ≈ 2 calls
* lookup:          1 supervisor call + 1 synthesis    ≈ 2 calls
* approve:         1 supervisor call + 1 collect call ≈ 2 calls
* refuse_then_retry: 1 supervisor call + 2 collect calls (0 supervisor calls on retry) ≈ 3 calls

Total:  ≈ 9 live LLM calls for the full Stage 4 live verification.

Prerequisites
~~~~~~~~~~~~~
* ``.env`` at project root must contain ``GROQ_API_KEY=...``
* SQLite DB seeded — run ``python -m parking_chatbot.db.seed_sqlite`` first if needed.
* ChromaDB seeded — run ``python scripts/seed_vector_db.py`` first if needed.

Design notes
~~~~~~~~~~~~
* Future dates (2030+) and unique space IDs per path prevent booking conflicts.
* The script uses MemorySaver (in-memory) for the supervisor graph, so no
  residual state leaks between demo runs.
* All four paths share the same seeded SQLite DB (``data/dynamic/parking.db``).
  The approve and refuse_then_retry paths use different spaces and dates to
  avoid overlap detection false positives.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import sys
import uuid

# Enable DEBUG logging for the parking_chatbot package so collect_node's
# per-message telemetry appears in the output (added for live diagnostics).
logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)-8s %(name)s  %(message)s",
    stream=sys.stderr,
)
logging.getLogger("parking_chatbot").setLevel(logging.DEBUG)
# Silence noisy third-party loggers
for _noisy in ("httpx", "httpcore", "openai", "groq", "aiosqlite",
               "mcp", "asyncio", "langchain", "langgraph"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from parking_chatbot.config import get_settings
from parking_chatbot.db.sqlite_db import ParkingDB
from parking_chatbot.models import ParkingSpace, SpaceStatus, SpaceType
from parking_chatbot.supervisor.graph import build_supervisor_graph

# ---------------------------------------------------------------------------
# ANSI colours (Windows-safe: only when stdout is a tty)
# ---------------------------------------------------------------------------

_USE_COLOUR = sys.stdout.isatty()

_C = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "cyan":    "\033[36m",
    "green":   "\033[32m",
    "yellow":  "\033[33m",
    "red":     "\033[31m",
    "magenta": "\033[35m",
    "blue":    "\033[34m",
}


def _c(colour: str, text: str) -> str:
    if not _USE_COLOUR:
        return text
    return f"{_C.get(colour, '')}{text}{_C['reset']}"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _banner(title: str) -> None:
    print()
    print(_c("bold", "─" * 64))
    print(_c("cyan", f"  {title}"))
    print(_c("bold", "─" * 64))


def _show_final_messages(state: dict, label: str = "Bot") -> None:
    """Print the last AIMessage that has non-empty content and no tool calls."""
    messages = state.get("messages", [])
    last_ai = next(
        (
            m for m in reversed(messages)
            if isinstance(m, AIMessage)
            and m.content
            and not getattr(m, "tool_calls", None)
        ),
        None,
    )
    if last_ai:
        content = last_ai.content
        # Handle structured content blocks (list of dicts)
        if isinstance(content, list):
            text = " ".join(
                block.get("text", "") for block in content
                if isinstance(block, dict)
            ).strip()
        else:
            text = str(content)
        print(f"  {_c('bold', label + ':')} {text}")
    else:
        print(f"  {_c('yellow', '(no AI message found)')}")


def _show_state_summary(values: dict) -> None:
    for key in ("user_name", "user_surname", "user_car_number",
                "reservation_space_id", "reservation_start_time",
                "reservation_end_time", "pending_reservation_id"):
        val = values.get(key)
        if val:
            print(f"  {_c('bold', key + ':')} {val}")


def _extract_interrupt_payload(graph, config: dict) -> dict | None:
    """Return the first interrupt payload found, or None (never exits)."""
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):
            return getattr(intr, "value", intr)
    return None


async def _run_to_interrupt(graph, initial_input: dict, config: dict) -> dict:
    """Invoke supervisor graph until it pauses; return interrupt payload.

    If no interrupt is found the full state telemetry is dumped first,
    then the script exits with status 1 — so we always have evidence.
    """
    try:
        await graph.ainvoke(initial_input, config)
    except GraphInterrupt:
        pass
    payload = _extract_interrupt_payload(graph, config)
    if payload is None:
        _dump_graph_telemetry(graph, config, "TELEMETRY — no interrupt found (failure dump)")
        print(_c("red", "  [ERROR] No interrupt found — see telemetry above."))
        sys.exit(1)
    return payload


def _dump_graph_telemetry(graph, config: dict, label: str = "TELEMETRY") -> None:
    """Print step-by-step state telemetry for offline diagnosis.

    Prints:
    * Parent-graph snapshot: values keys, next, task count/names/interrupt counts
    * Subgraph (HITL) state via ``subgraphs=True`` when a task is paused
    * Every message in the parent-state message list with type, truncated
      content, tool_calls, and tool_call_id (for ToolMessage)
    """
    from parking_chatbot.hitl.state import fields_complete  # local import – avoid cycle

    print()
    print(_c("magenta", f"  ╔══ {label} ══╗"))
    snap = graph.get_state(config)

    # ── snapshot basics ────────────────────────────────────────────────────
    print(f"  snap.values keys      : {list(snap.values.keys())}")
    print(f"  snap.next             : {snap.next}")
    print(f"  num tasks             : {len(snap.tasks)}")
    for i, task in enumerate(snap.tasks):
        interrupts = getattr(task, "interrupts", [])
        print(f"  task[{i}]  name={task.name!r}  interrupts={len(interrupts)}")

    # ── parent booking_retry_pending (if present) ──────────────────────────
    brp = snap.values.get("booking_retry_pending")
    print(f"  booking_retry_pending : {brp!r}")
    print(f"  route                 : {snap.values.get('route')!r}")

    # ── subgraph (HITL) inner state ────────────────────────────────────────
    try:
        snap2 = graph.get_state(config, subgraphs=True)
        for i, task in enumerate(snap2.tasks):
            st = getattr(task, "state", None)
            if st is None:
                continue
            sv = st.values
            print(f"\n  ── subgraph inner state  task[{i}] ({task.name}) ──")
            _HITL_FIELDS = [
                "collect_error",
                "user_name", "user_surname", "user_car_number",
                "reservation_space_id", "reservation_start_time",
                "reservation_end_time", "pending_reservation_id",
                "available_alternatives", "approval_decision", "refusal_reason",
            ]
            for f in _HITL_FIELDS:
                v = sv.get(f)
                print(f"    {f:<30}: {v!r}")
            try:
                print(f"    {'fields_complete()':<30}: {fields_complete(sv)}")
            except Exception as _e:
                print(f"    fields_complete() error: {_e}")
    except Exception as exc:
        print(f"  (subgraphs=True error: {type(exc).__name__}: {exc})")

    # ── all messages in parent state ───────────────────────────────────────
    messages = snap.values.get("messages", [])
    print(f"\n  ── parent messages ({len(messages)} total) ──")
    for j, msg in enumerate(messages):
        mtype = type(msg).__name__
        raw = msg.content or ""
        if isinstance(raw, list):
            raw = " ".join(
                b.get("text", "") for b in raw if isinstance(b, dict)
            )
        short = str(raw)[:80].replace("\n", "\\n")
        tcs = getattr(msg, "tool_calls", None) or []
        tc_str = ""
        if tcs:
            tc_str = "  tc=" + str(
                [{"name": t["name"], "args": t.get("args", {})} for t in tcs]
            )
        tcid = getattr(msg, "tool_call_id", None)
        tcid_str = f"  tool_call_id={tcid!r}" if tcid else ""
        print(f"  [{j:02d}] {mtype:<15} {short!r}{tc_str}{tcid_str}")

    print(_c("magenta", "  ╚" + "═" * (len(label) + 6) + "╝"))
    print()


def _fresh_graph() -> tuple:
    """Return a (graph, config) pair with a fresh in-memory checkpointer."""
    graph = build_supervisor_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, config


# ---------------------------------------------------------------------------
# Demo-space seeding
# ---------------------------------------------------------------------------

_DEMO_SPACES = [
    ParkingSpace(
        space_id="SV-D1",
        zone="SV",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
        floor=1,
        notes="Demo space — approve path",
    ),
    ParkingSpace(
        space_id="SV-D2",
        zone="SV",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
        floor=1,
        notes="Demo space — refuse_then_retry path",
    ),
]


async def _ensure_demo_spaces() -> None:
    """Insert SV-D1 and SV-D2 into the DB if they don't already exist.

    Uses ``get_parking_space`` to check existence first so the demo is
    safe to re-run without raising ``IntegrityError``.
    """
    settings = get_settings()
    db = ParkingDB(settings.sqlite_path)
    await db.init_schema()
    for space in _DEMO_SPACES:
        existing = await db.get_parking_space(space.space_id)
        if existing is None:
            await db.add_parking_space(space)
            print(f"  {_c('cyan', 'Seeded demo space:')} {space.space_id}")


# ---------------------------------------------------------------------------
# Path: info
# ---------------------------------------------------------------------------


async def demo_info() -> None:
    """RAG path: supervisor routes an information question to the RAG agent."""
    _banner("SUPERVISOR DEMO — PATH: info")
    print("  Strategy: user asks a factual question → supervisor routes to RAG agent.")
    print()

    graph, config = _fresh_graph()
    user_msg = HumanMessage(content="What are the parking opening hours?")
    print(f"  {_c('green', 'User:')} {user_msg.content}\n")
    print("  Invoking supervisor graph … (1–2 LLM calls)")

    await graph.ainvoke({"messages": [user_msg]}, config)

    snap = graph.get_state(config)
    _banner("Response")
    _show_final_messages(snap.values)
    print(f"\n  Route cleared: {snap.values.get('route') is None}")
    print(_c("green", "\n  info path complete.\n"))


# ---------------------------------------------------------------------------
# Path: lookup
# ---------------------------------------------------------------------------


async def demo_lookup() -> None:
    """MCP tool path: supervisor calls list_parking_spaces directly."""
    _banner("SUPERVISOR DEMO — PATH: lookup")
    print("  Strategy: user asks for available spaces → supervisor calls MCP tool directly.")
    print()

    graph, config = _fresh_graph()
    user_msg = HumanMessage(content="List all available parking spaces for me please.")
    print(f"  {_c('green', 'User:')} {user_msg.content}\n")
    print("  Invoking supervisor graph … (~2 LLM calls: tool dispatch + synthesis)")

    await graph.ainvoke({"messages": [user_msg]}, config)

    snap = graph.get_state(config)
    _banner("Response")
    _show_final_messages(snap.values)
    print(_c("green", "\n  lookup path complete.\n"))


# ---------------------------------------------------------------------------
# Path: approve
# ---------------------------------------------------------------------------


async def demo_approve() -> None:
    """Full HITL approve path through the supervisor."""
    _banner("SUPERVISOR DEMO — PATH: approve")
    print("  Strategy: booking request → supervisor → HITL → interrupt → auto-approve.")
    print()

    print("  Ensuring demo spaces are seeded …")
    await _ensure_demo_spaces()
    print()

    graph, config = _fresh_graph()

    # Year 2030, random month/day to avoid collision with other demo paths
    _m = random.randint(1, 12)
    _d = random.randint(1, 28)
    start_ts = f"2030-{_m:02d}-{_d:02d}T10:00:00+00:00"
    end_ts   = f"2030-{_m:02d}-{_d:02d}T12:00:00+00:00"
    space_id = "SV-D1"   # unique to this path

    user_msg = HumanMessage(
        content=(
            f"Hi! I'd like to book parking space {space_id}. "
            f"First name: Alex, surname: Demo, car plate AB12CDE. "
            f"Reservation from {start_ts} to {end_ts}."
        )
    )
    print(f"  {_c('green', 'User:')} {user_msg.content}\n")
    print("  Step 1 — Supervisor routes to HITL, collect LLM extracts fields …")

    payload = await _run_to_interrupt(graph, {"messages": [user_msg]}, config)

    _banner("Step 2 — Graph paused at interrupt (approval required)")
    print("  Reservation surfaced to approver:\n")
    for k, v in payload.items():
        if k != "action_required":
            print(f"  {_c('bold', k + ':')} {v}")
    print()
    print(_c("yellow", f"  [{payload.get('action_required', 'APPROVE or REFUSE')}]"))

    _banner("Step 3 — Auto-approving (demo mode)")
    print(f"  Decision: {_c('green', 'APPROVE')}\n")

    final = await graph.ainvoke(Command(resume={"decision": "approve"}), config)

    _banner("Step 4 — Final message to user")
    _show_final_messages(final)
    print(_c("green", "\n  approve path complete.\n"))


# ---------------------------------------------------------------------------
# Path: refuse_then_retry
# ---------------------------------------------------------------------------


async def demo_refuse_then_retry() -> None:
    """Refuse path + retry via supervisor short-circuit."""
    _banner("SUPERVISOR DEMO — PATH: refuse_then_retry")
    print("  Strategy: refuse first, then user retries — supervisor short-circuits LLM.")
    print()

    print("  Ensuring demo spaces are seeded …")
    await _ensure_demo_spaces()
    print()

    graph, config = _fresh_graph()

    _m = random.randint(1, 12)
    _d = random.randint(1, 28)
    start_ts = f"2030-{_m:02d}-{_d:02d}T14:00:00+00:00"
    end_ts   = f"2030-{_m:02d}-{_d:02d}T16:00:00+00:00"
    space_id = "SV-D2"   # unique to this path

    user_msg = HumanMessage(
        content=(
            f"Please book space {space_id} for me. "
            f"First name: Jordan, surname: Retry, plate XY34ZZZ. "
            f"From {start_ts} to {end_ts}."
        
        )
    )
    print(f"  {_c('green', 'User:')} {user_msg.content}\n")
    print("  Step 1 — Supervisor routes to HITL → interrupt reached …")

    payload = await _run_to_interrupt(graph, {"messages": [user_msg]}, config)
    booking_id_first = payload.get("reservation_id")

    _dump_graph_telemetry(
        graph, config,
        "TELEMETRY — after Step 1 (first HITL interrupt)"
    )

    _banner("Step 2 — First interrupt reached")
    print(f"  Pending booking ID: {booking_id_first}")

    _banner("Step 3 — Refusing (demo mode)")
    print(f"  Decision: {_c('red', 'REFUSE')}  reason=demo refusal\n")
    refuse_state = await graph.ainvoke(
        Command(resume={"decision": "refuse", "reason": "demo refusal — testing retry"}),
        config,
    )
    _show_final_messages(refuse_state, label="Bot (decline)")

    snap_after_refuse = graph.get_state(config)
    flag = snap_after_refuse.values.get("booking_retry_pending")
    print(f"\n  booking_retry_pending in state: {_c('yellow', str(flag))}")

    _dump_graph_telemetry(
        graph, config,
        "TELEMETRY — after Step 3 (refuse complete, before retry)"
    )

    _banner("Step 4 — User retries")
    retry_msg = HumanMessage(content="Please try again with the same details.")
    print(f"  {_c('green', 'User:')} {retry_msg.content}")
    print()
    print(
        "  Supervisor will SHORT-CIRCUIT (no LLM call) — "
        "booking_retry_pending flag detected."
    )

    payload2 = await _run_to_interrupt(graph, {"messages": [retry_msg]}, config)
    booking_id_retry = payload2.get("reservation_id")

    _dump_graph_telemetry(
        graph, config,
        "TELEMETRY — after Step 4 (second HITL interrupt)"
    )

    _banner("Step 5 — Second interrupt reached (retry)")
    print(f"  New pending booking ID: {booking_id_retry}")
    print(f"  Original fields preserved: name={payload2.get('name')}, "
          f"space={payload2.get('space_id')}")

    _banner("Step 6 — Auto-approving retry")
    print(f"  Decision: {_c('green', 'APPROVE')}\n")
    final = await graph.ainvoke(Command(resume={"decision": "approve"}), config)

    _banner("Step 7 — Final message to user")
    _show_final_messages(final)

    snap_final = graph.get_state(config)
    final_flag = snap_final.values.get("booking_retry_pending")
    print(f"\n  booking_retry_pending cleared: {_c('green', str(not final_flag))}")
    print(_c("green", "\n  refuse_then_retry path complete.\n"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_PATHS = {
    "info":             demo_info,
    "lookup":           demo_lookup,
    "approve":          demo_approve,
    "refuse_then_retry": demo_refuse_then_retry,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-agent supervisor demo — Stage 4 live verification"
    )
    parser.add_argument(
        "--path",
        choices=list(_PATHS),
        default="info",
        help="Which demo path to run (default: info)",
    )
    args = parser.parse_args()

    demo_fn = _PATHS[args.path]
    asyncio.run(demo_fn())


if __name__ == "__main__":
    main()
