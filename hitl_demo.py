"""Interactive HITL demo — approve and refuse paths.

Usage
-----
Run from the project root with the virtual environment activated::

    python hitl_demo.py [--path approve|refuse]

The demo uses the **real LLM** (Groq) to collect reservation details from a
single packed message, then pauses for human approval.  To keep token usage
minimal the user message bundles all six required fields so the LLM needs
only one turn to extract them.

Token budget
~~~~~~~~~~~~
* 1 LLM call for collection (system prompt + 1 user message + tool call)
* No LLM calls during availability check, approval, or confirmation

Prerequisites
~~~~~~~~~~~~~
* ``.env`` at project root must contain ``GROQ_API_KEY=...``
* SQLite DB must exist with at least one parking space.  Run the seeding
  script first if needed::

      python -m parking_chatbot.db.seed_sqlite

Paths demonstrated
~~~~~~~~~~~~~~~~~~
``approve``  (default)
    Collect → validate → availability → INTERRUPT
    Human types ``approve`` → approved_node writes to DB → confirmation.

``refuse``
    Collect → validate → availability → INTERRUPT
    Human types ``refuse`` (+ optional reason) → refused_node → decline msg.
"""

from __future__ import annotations

import argparse
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

# Defer heavy imports so errors surface cleanly
from parking_chatbot.hitl.graph import build_hitl_graph

# ---------------------------------------------------------------------------
# ANSI colours (Windows-safe: only used if stdout is a tty)
# ---------------------------------------------------------------------------

_USE_COLOUR = sys.stdout.isatty()

_C = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "cyan": "\033[36m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "red": "\033[31m",
    "magenta": "\033[35m",
}


def _c(colour: str, text: str) -> str:
    if not _USE_COLOUR:
        return text
    return f"{_C.get(colour, '')}{text}{_C['reset']}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _banner(title: str) -> None:
    print()
    print(_c("bold", f"{'─' * 60}"))
    print(_c("cyan", f"  {title}"))
    print(_c("bold", f"{'─' * 60}"))


def _print_state_summary(values: dict) -> None:
    """Print the key reservation fields from the current graph state."""
    fields = [
        ("Name",       f"{values.get('user_name')} {values.get('user_surname')}"),
        ("Plate",      values.get("user_car_number")),
        ("Space",      values.get("reservation_space_id")),
        ("Start",      values.get("reservation_start_time")),
        ("End",        values.get("reservation_end_time")),
        ("Booking ID", values.get("pending_reservation_id")),
    ]
    for label, value in fields:
        if value:
            print(f"  {_c('bold', label+':')} {value}")


def _run_to_interrupt(graph, initial_input: dict, config: dict) -> dict:
    """Run graph to the approval interrupt; return the interrupt payload."""
    try:
        graph.invoke(initial_input, config)
    except GraphInterrupt:
        pass  # state is checkpointed; we'll read it below

    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        for intr in getattr(task, "interrupts", ()):
            return getattr(intr, "value", intr)

    # If we get here, no interrupt was reached — surface the error
    print(_c("red", "\n[ERROR] Graph did not reach the approval interrupt."))
    print(f"  next={snapshot.next}")
    print(f"  collect_error={snapshot.values.get('collect_error')}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def run_demo(path: str) -> None:
    """Execute the chosen demo path interactively."""

    _banner("HITL Parking Reservation Demo")
    print(f"  Path: {_c('yellow', path.upper())}")
    print()
    print("  The LLM will extract reservation details from a single packed message.")
    print("  Token usage is minimal — one LLM turn for collection.\n")

    # Build graph with a fresh in-memory checkpointer
    graph = build_hitl_graph(MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # ── Packed user message with all six fields ──────────────────────────────
    # Year 2030 is far enough in the future that no real reservations exist
    # there; a random month+day means back-to-back demo runs on the same
    # space can't collide even within the same process.
    import random as _random
    space_id = "A-01" if path == "approve" else "A-02"
    _month = _random.randint(1, 12)
    _day   = _random.randint(1, 28)   # safe for every month
    start_ts = f"2030-{_month:02d}-{_day:02d}T10:00:00+00:00"
    end_ts   = f"2030-{_month:02d}-{_day:02d}T12:00:00+00:00"

    user_message = HumanMessage(
        content=(
            "Hi! I'd like to book a parking space. "
            f"My name is Alex Demo, car plate AB12CDE. "
            f"I want space {space_id} from {start_ts} "
            f"to {end_ts}."
        )
    )

    _banner("Step 1 — Collection (LLM live)")
    print(f"  User: {_c('green', user_message.content)}\n")
    print("  Invoking LLM … (one API call)")

    payload = _run_to_interrupt(graph, {"messages": [user_message]}, config)

    # ── Show collected state ─────────────────────────────────────────────────
    snapshot = graph.get_state(config)
    _banner("Step 2 — Interrupt reached (graph paused for human approval)")
    print("  Reservation details surfaced to approver:\n")
    for k, v in payload.items():
        if k != "action_required":
            print(f"  {_c('bold', k+':')} {v}")
    print()
    print(_c("yellow", f"  [{payload['action_required']}]"))

    # ── Simulate or gather human decision ───────────────────────────────────
    _banner("Step 3 — Human approval decision")

    if path == "approve":
        print(f"  Demo mode: auto-{_c('green', 'APPROVING')} the request.\n")
        decision = "approve"
        reason = None
    else:
        print(f"  Demo mode: auto-{_c('red', 'REFUSING')} the request.\n")
        decision = "refuse"
        reason = "Demo refusal — no reason provided."

    # ── Resume the graph ─────────────────────────────────────────────────────
    _banner("Step 4 — Resuming graph")
    resume_value: dict = {"decision": decision}
    if reason:
        resume_value["reason"] = reason

    try:
        final_state = graph.invoke(Command(resume=resume_value), config)
    except GraphInterrupt:
        print(_c("red", "  [ERROR] Unexpected second interrupt."))
        sys.exit(1)

    # ── Show final message ───────────────────────────────────────────────────
    _banner("Step 5 — Final message to user")
    messages = final_state.get("messages", [])
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    if last_ai:
        print(f"  {_c('bold', 'Bot:') } {last_ai.content}")
    else:
        print("  (no bot message found)")

    _banner("Demo complete")
    snapshot = graph.get_state(config)
    print(f"  Graph state: next={snapshot.next or '(END)'}")
    print(_c("green", "\n  Done.\n"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HITL demo: approve or refuse path")
    parser.add_argument(
        "--path",
        choices=["approve", "refuse"],
        default="approve",
        help="Which demo path to run (default: approve)",
    )
    args = parser.parse_args()
    run_demo(args.path)
