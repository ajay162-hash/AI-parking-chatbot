"""Interactive CLI conversation loop for the parking chatbot.

Run directly::

    python -m parking_chatbot.chat

Or via the installed script entry-point (if defined in ``pyproject.toml``)::

    parking-chat

Conversation flow
-----------------
1. Print a welcome banner.
2. Read user input from stdin in a loop.
3. Package the input as a :class:`~langchain_core.messages.HumanMessage` and
   feed it into the compiled LangGraph via :func:`~parking_chatbot.agent.graph.get_graph`.
4. Extract the last :class:`~langchain_core.messages.AIMessage` from the
   returned state and print it.
5. Repeat until the user types ``quit`` / ``exit`` / ``bye`` or sends EOF
   (Ctrl-D / Ctrl-Z).

PII note
--------
The chatbot's own output is passed through the PII filter before printing so
that any sensitive data inadvertently returned by a tool is stripped from the
terminal output.
"""

from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, HumanMessage

from parking_chatbot.agent.graph import get_graph
from parking_chatbot.agent.state import initial_state
from parking_chatbot.guardrails.pii_filter import get_pii_filter

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

_BANNER = """
╔══════════════════════════════════════════════════════╗
║         Parking Reservation Chatbot  v1.0            ║
║  Type 'quit', 'exit', or 'bye' to end the session.  ║
╚══════════════════════════════════════════════════════╝
"""

_EXIT_COMMANDS = frozenset({"quit", "exit", "bye", "q"})


# ---------------------------------------------------------------------------
# Core chat loop
# ---------------------------------------------------------------------------


def run_chat(
    *,
    stream: bool = True,
    input_fn=None,
    output_fn=None,
) -> None:
    """Start an interactive chatbot session.

    Parameters
    ----------
    stream:
        If ``True`` (default) the graph is invoked and the response is
        extracted from the final state.  Set to ``False`` in tests to
        suppress actual LLM calls.
    input_fn:
        Callable used to read user input.  Defaults to the built-in
        :func:`input`.  Override in tests to supply scripted input.
    output_fn:
        Callable used to print output.  Defaults to :func:`print`.
        Override in tests to capture output.
    """
    if input_fn is None:
        input_fn = input
    if output_fn is None:
        output_fn = print

    pf = get_pii_filter()
    graph = get_graph()
    state = initial_state()

    output_fn(_BANNER)

    while True:
        try:
            user_input = input_fn("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in _EXIT_COMMANDS:
            output_fn("Chatbot: Goodbye! Have a great day.")
            break

        # Append the human message and invoke the graph
        state["messages"] = [*state.get("messages", []), HumanMessage(content=user_input)]

        try:
            result = graph.invoke(dict(state))
        except Exception as exc:  # noqa: BLE001
            output_fn(f"Chatbot: Sorry, something went wrong ({exc}). Please try again.")
            continue

        # Merge the updated state (LangGraph returns full state)
        state.update(result)

        # Find the last AI message
        ai_reply = ""
        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content:
                ai_reply = msg.content
                break

        if not ai_reply:
            ai_reply = "I'm not sure how to respond to that. Could you rephrase?"

        output_fn(f"Chatbot: {pf.filter(ai_reply)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for ``python -m parking_chatbot.chat``."""
    run_chat()


if __name__ == "__main__":
    main()
