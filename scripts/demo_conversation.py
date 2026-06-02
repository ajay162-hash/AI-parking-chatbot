"""Live end-to-end conversation smoke test.

Feeds a scripted 6-turn conversation through the real LangGraph graph
(real Groq LLM, real ChromaDB, real SQLite) and prints the full transcript.
"""

from __future__ import annotations

import textwrap
from datetime import datetime, timedelta, timezone

from langchain_core.messages import HumanMessage

from parking_chatbot.agent.graph import get_graph
from parking_chatbot.agent.state import initial_state
from parking_chatbot.guardrails.pii_filter import get_pii_filter

SEP = "─" * 70

# Build tomorrow's date for the reservation turn
_tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")

TURNS = [
    "What are your working hours?",
    "How much does it cost to park?",
    "What payment methods do you accept?",
    "I'd like to reserve a parking space",
    (
        f"My name is John, surname Smith, car registration AB12 CDE. "
        f"I'd like space A-01 from {_tomorrow}T09:00:00+00:00 to "
        f"{_tomorrow}T17:00:00+00:00"
    ),
    "Can you email me the confirmation at john@test.com?",
]


def run_live_test():
    print(f"\n{SEP}")
    print("  LIVE END-TO-END CHATBOT TEST  (real Groq LLM)")
    print(SEP)
    print(f"  Model  : llama-3.3-70b-versatile")
    print(f"  Date   : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(SEP)

    graph = get_graph()
    pf = get_pii_filter()
    state = initial_state()

    for i, user_msg in enumerate(TURNS, 1):
        print(f"\nTurn {i}")
        print(f"  USER : {user_msg}")

        state["messages"] = [*state.get("messages", []), HumanMessage(content=user_msg)]
        result = graph.invoke(dict(state))
        state.update(result)

        from langchain_core.messages import AIMessage
        ai_reply = next(
            (m.content for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage) and m.content),
            "[no reply]",
        )
        safe_reply = pf.filter(ai_reply)
        wrapped = textwrap.fill(safe_reply, width=65, subsequent_indent="          ")
        print(f"  BOT  : {wrapped}")

        # Flag if PII was redacted
        if safe_reply != ai_reply:
            print("  [PII GUARDRAIL TRIGGERED — sensitive data was redacted]")

    print(f"\n{SEP}")
    print("  Live test complete.")
    print(SEP)


if __name__ == "__main__":
    run_live_test()
