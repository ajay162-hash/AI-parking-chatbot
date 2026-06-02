"""Offline diagnostic for the refuse_then_retry supervisor path.

NO live LLM calls — all LLM interactions are replaced by realistic mocks
that mirror what Groq returns in the M11 integration tests.

Purpose
-------
Run this script BEFORE any live attempt.  If the graph reaches both
interrupts and approves cleanly with mocks, the root cause of live
failures is a live-LLM behaviour difference (wrong routing, wrong field
extraction format, etc.).  If the graph fails with mocks too, the bug is
in the graph / state code itself.

Usage
-----
    python diagnose_refuse_retry.py            # default: run full flow
    python diagnose_refuse_retry.py --verbose  # also show logging.DEBUG output

The script does NOT touch the real parking.db; it creates a fresh SQLite
file in a temp directory and removes it on exit.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

# ── Activate .env so config does not fail (GROQ_API_KEY not needed offline) ──
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Ensure we never accidentally hit the real Groq API: set a dummy key if absent
os.environ.setdefault("GROQ_API_KEY", "offline-diagnostic-dummy-key")

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(levelname)-8s %(name)s:%(lineno)d  %(message)s"
logging.basicConfig(level=logging.WARNING, format=_LOG_FORMAT)
log = logging.getLogger("diagnose")


def _enable_verbose() -> None:
    """Set all relevant loggers to DEBUG so collect_node telemetry is visible."""
    logging.getLogger().setLevel(logging.DEBUG)
    logging.getLogger("parking_chatbot").setLevel(logging.DEBUG)


# ---------------------------------------------------------------------------
# ANSI colours (Windows-safe when not a tty)
# ---------------------------------------------------------------------------

_USE_COLOUR = sys.stdout.isatty()
_C = {
    "reset": "\033[0m", "bold": "\033[1m",
    "cyan": "\033[36m", "green": "\033[32m",
    "yellow": "\033[33m", "red": "\033[31m",
    "magenta": "\033[35m",
}

def _c(colour: str, text: str) -> str:
    return f"{_C.get(colour, '')}{text}{_C['reset']}" if _USE_COLOUR else text

def _banner(title: str) -> None:
    print()
    print(_c("bold", "─" * 70))
    print(_c("cyan", f"  {title}"))
    print(_c("bold", "─" * 70))

# ---------------------------------------------------------------------------
# Telemetry helper (same logic as supervisor_demo._dump_graph_telemetry)
# ---------------------------------------------------------------------------

def _dump_telemetry(graph: Any, config: dict, label: str) -> None:
    from parking_chatbot.hitl.state import fields_complete

    print()
    print(_c("magenta", f"  ╔══ {label} ══╗"))
    snap = graph.get_state(config)

    print(f"  snap.values keys      : {list(snap.values.keys())}")
    print(f"  snap.next             : {snap.next}")
    print(f"  num tasks             : {len(snap.tasks)}")
    for i, task in enumerate(snap.tasks):
        interrupts = getattr(task, "interrupts", [])
        print(f"  task[{i}]  name={task.name!r}  interrupts={len(interrupts)}")

    print(f"  booking_retry_pending : {snap.values.get('booking_retry_pending')!r}")
    print(f"  route                 : {snap.values.get('route')!r}")

    # Subgraph (HITL) inner state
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

    # All parent-state messages
    messages = snap.values.get("messages", [])
    print(f"\n  ── parent messages ({len(messages)} total) ──")
    for j, msg in enumerate(messages):
        mtype = type(msg).__name__
        raw = msg.content or ""
        if isinstance(raw, list):
            raw = " ".join(b.get("text", "") for b in raw if isinstance(b, dict))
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


# ---------------------------------------------------------------------------
# Interrupt helper
# ---------------------------------------------------------------------------

def _extract_interrupt_payload(graph: Any, config: dict) -> dict:
    snap = graph.get_state(config)
    for task in snap.tasks:
        for intr in getattr(task, "interrupts", ()):
            return getattr(intr, "value", intr)
    return {}


async def _run_to_interrupt(graph: Any, initial_input: dict, config: dict) -> dict:
    try:
        await graph.ainvoke(initial_input, config)
    except GraphInterrupt:
        pass
    return _extract_interrupt_payload(graph, config)


# ---------------------------------------------------------------------------
# Mock-LLM factories
# ---------------------------------------------------------------------------

_SPACE_ID  = "SV-DIAG-01"
_START_TS  = "2031-03-15T10:00:00+00:00"
_END_TS    = "2031-03-15T12:00:00+00:00"
_NAME      = "Dana Diag"
_SURNAME   = "Diag"
_PLATE     = "DX99TES"


def _make_supervisor_llm() -> MagicMock:
    """Supervisor LLM: called once with a booking intent; returns transfer_to_hitl_agent."""
    tc_id = f"mock_sv_{uuid.uuid4().hex[:8]}"
    response = AIMessage(
        content="",
        tool_calls=[{
            "id":   tc_id,
            "name": "transfer_to_hitl_agent",
            "args": {"reason": "User wants to book a parking space."},
            "type": "tool_call",
        }],
    )
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=response)
    return llm


def _make_collect_llm(call_count_tracker: list) -> MagicMock:
    """Collect LLM: called once per turn; first call extracts all fields at once.

    This mirrors how the M11 integration-test fixture works.  A real Groq
    call might split extraction across turns; if the mock succeeds but the
    live run fails, that's the smoking gun — Groq is NOT extracting all
    fields in one shot from the packed user message.
    """
    tc_id = f"mock_col_{uuid.uuid4().hex[:8]}"
    first_response = AIMessage(
        content="",
        tool_calls=[{
            "id":   tc_id,
            "name": "update_reservation_fields",
            "args": {
                "name":       "Dana",
                "surname":    _SURNAME,
                "car_number": _PLATE,
                "space_id":   _SPACE_ID,
                "start_time": _START_TS,
                "end_time":   _END_TS,
            },
            "type": "tool_call",
        }],
    )
    # On retry (second HITL invocation) the fields are already in state;
    # collect_node won't be reached because fields_complete returns True.
    # Provide a second response anyway as a safety net.
    second_response = AIMessage(content="", tool_calls=[{
        "id":   f"mock_col2_{uuid.uuid4().hex[:8]}",
        "name": "update_reservation_fields",
        "args": {
            "name":       "Dana",
            "surname":    _SURNAME,
            "car_number": _PLATE,
            "space_id":   _SPACE_ID,
            "start_time": _START_TS,
            "end_time":   _END_TS,
        },
        "type": "tool_call",
    }])

    def _side_effect(*args, **kwargs):
        call_count_tracker.append(1)
        call_num = len(call_count_tracker)
        log.debug("collect LLM mock call #%d", call_num)
        return second_response if call_num > 1 else first_response

    llm = MagicMock()
    llm.invoke = MagicMock(side_effect=_side_effect)
    return llm


# ---------------------------------------------------------------------------
# DB setup helpers
# ---------------------------------------------------------------------------

async def _seed_db(db_path: Path) -> None:
    from parking_chatbot.config import get_settings
    from parking_chatbot.db.sqlite_db import ParkingDB
    from parking_chatbot.models import ParkingSpace, SpaceStatus, SpaceType

    get_settings.cache_clear()
    db = ParkingDB(db_path)
    await db.init_schema()
    await db.add_parking_space(ParkingSpace(
        space_id=_SPACE_ID,
        zone="DIAG",
        space_type=SpaceType.STANDARD,
        status=SpaceStatus.AVAILABLE,
        price_per_hour=3.50,
    ))
    log.debug("Seeded space %s in %s", _SPACE_ID, db_path)
    return db


# ---------------------------------------------------------------------------
# Main diagnostic flow
# ---------------------------------------------------------------------------

async def run_diagnostic() -> None:
    from unittest.mock import patch

    from parking_chatbot.supervisor.graph import build_supervisor_graph

    collect_calls: list[int] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "diag.db"
        os.environ["SQLITE_PATH"] = str(db_path)

        from parking_chatbot.config import get_settings
        get_settings.cache_clear()

        db = await _seed_db(db_path)

        sv_llm  = _make_supervisor_llm()
        col_llm = _make_collect_llm(collect_calls)

        graph  = build_supervisor_graph(checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": f"diag-{uuid.uuid4().hex[:8]}"}}

        user_msg = HumanMessage(
            content=(
                f"Please book space {_SPACE_ID} for me. "
                f"Name: Dana Diag, plate {_PLATE}. "
                f"From {_START_TS} to {_END_TS}."
            )
        )

        _banner("OFFLINE DIAGNOSTIC — refuse_then_retry")
        print(f"  DB path   : {db_path}")
        print(f"  Space ID  : {_SPACE_ID}")
        print(f"  Start     : {_START_TS}")
        print(f"  End       : {_END_TS}")
        print(f"  User msg  : {user_msg.content}")

        with patch("parking_chatbot.supervisor.nodes._get_llm",     return_value=sv_llm), \
             patch("parking_chatbot.hitl.nodes._get_collect_llm",   return_value=col_llm):

            # ── Step 1: initial booking request ───────────────────────────
            _banner("STEP 1 — ainvoke (booking request → expect HITL interrupt)")
            payload1 = await _run_to_interrupt(graph, {"messages": [user_msg]}, config)
            print(f"  Interrupt payload: {payload1}")
            _dump_telemetry(graph, config, "AFTER STEP 1 (first interrupt)")

            if not payload1:
                print(_c("red", "  ✗ FAIL: no interrupt payload — graph did not pause at HITL."))
                print("    → Check: did supervisor route to hitl_agent?")
                print("    → Check: did collect_node reach fields_complete?")
                print("    → Check: did availability_node succeed?")
                return

            print(_c("green", "  ✓ PASS: interrupt reached with payload."))

            # ── Step 2: refuse ────────────────────────────────────────────
            _banner("STEP 2 — Command(resume=refuse)")
            refuse_result = await graph.ainvoke(
                Command(resume={"decision": "refuse", "reason": "diagnostic refusal"}),
                config,
            )
            messages_after_refuse = refuse_result.get("messages", [])
            print(f"  Messages after refuse: {len(messages_after_refuse)}")
            _dump_telemetry(graph, config, "AFTER STEP 2 (refuse)")

            snap_r = graph.get_state(config)
            brp = snap_r.values.get("booking_retry_pending")
            if not brp:
                print(_c("red", f"  ✗ FAIL: booking_retry_pending={brp!r} — expected True."))
                print("    → Check: did refused_node set booking_retry_pending=True?")
                return
            print(_c("green", f"  ✓ PASS: booking_retry_pending={brp!r}"))

            # ── Step 3: retry ─────────────────────────────────────────────
            _banner("STEP 3 — retry message (expect short-circuit + second interrupt)")
            retry_msg = HumanMessage(content="Please try again with the same details.")
            print(f"  supervisor LLM mock calls so far : {sv_llm.ainvoke.call_count}")
            print("  (should NOT increase — short-circuit fires before LLM routing)")

            payload2 = await _run_to_interrupt(graph, {"messages": [retry_msg]}, config)
            print(f"  Interrupt payload: {payload2}")
            _dump_telemetry(graph, config, "AFTER STEP 3 (second interrupt)")

            sv_calls_after_retry = sv_llm.ainvoke.call_count
            print(f"  supervisor LLM calls after retry : {sv_calls_after_retry}")
            if sv_calls_after_retry != 1:
                print(_c("red",
                    f"  ✗ FAIL: supervisor LLM called {sv_calls_after_retry} times "
                    f"(expected 1). Short-circuit did NOT fire."
                ))
            else:
                print(_c("green", "  ✓ PASS: supervisor LLM called exactly once (short-circuit worked)."))

            if not payload2:
                print(_c("red", "  ✗ FAIL: no interrupt payload on retry — graph did not pause."))
                print("    → Check: did collect_node see all fields still in state?")
                print("    → Check: fields_complete() return value above.")
                return

            print(_c("green", "  ✓ PASS: second interrupt reached."))

            bid1 = payload1.get("reservation_id")
            bid2 = payload2.get("reservation_id")
            print(f"  reservation_id attempt 1 : {bid1}")
            print(f"  reservation_id attempt 2 : {bid2}")
            if bid1 and bid2 and bid1 == bid2:
                print(_c("yellow",
                    "  ⚠ WARNING: same reservation_id on both attempts — "
                    "validate_node may not have re-run."
                ))
            elif bid1 != bid2:
                print(_c("green", "  ✓ Different reservation IDs — validate_node re-ran correctly."))

            # ── Step 4: approve ───────────────────────────────────────────
            _banner("STEP 4 — Command(resume=approve)")
            final = await graph.ainvoke(
                Command(resume={"decision": "approve"}),
                config,
            )
            _dump_telemetry(graph, config, "AFTER STEP 4 (final approve)")

            from parking_chatbot.db.sqlite_db import ParkingDB
            db2 = ParkingDB(db_path)
            reservations = await db2.list_reservations()
            print(f"\n  DB reservations written : {len(reservations)}")
            if len(reservations) == 1:
                r = reservations[0]
                print(f"  reservation_id : {r.reservation_id}")
                print(f"  status         : {r.status}")
                print(_c("green", "\n  ✓ FULL FLOW PASSED with mock LLMs."))
                print()
                print("  ┌─────────────────────────────────────────────────────────┐")
                print("  │  Interpretation:                                         │")
                print("  │  The graph logic is correct.  If live runs fail, the     │")
                print("  │  root cause is a live-LLM behaviour difference:          │")
                print("  │    • Groq may NOT extract all fields in one tool call    │")
                print("  │    • Groq may hallucinate an extra human turn            │")
                print("  │    • Groq may return a text reply instead of tool_call   │")
                print("  │  Check the collect_node DEBUG logs from the live run.    │")
                print("  └─────────────────────────────────────────────────────────┘")
            elif len(reservations) == 0:
                print(_c("red", "  ✗ FAIL: no DB write after approve — approved_node did not persist."))
            else:
                print(_c("yellow",
                    f"  ✗ FAIL: {len(reservations)} DB rows (expected 1) — duplicate write!"))

            print(f"\n  collect LLM total calls : {len(collect_calls)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline diagnostic for the refuse_then_retry supervisor path."
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG logging (shows collect_node message telemetry).",
    )
    args = parser.parse_args()
    if args.verbose:
        _enable_verbose()
    asyncio.run(run_diagnostic())


if __name__ == "__main__":
    main()
