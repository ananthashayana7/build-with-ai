"""AI Agents From Scratch, lesson 7: test your agent with evals.

python evals.py      (runs every case 3 times with your Ollama model)
"""
import tempfile
from pathlib import Path

import agent

REPEATS = 3        # models can act differently each time, so run every case more than once

# Test cases: real customer questions, and what a good run must do
CASES = [
    {"name": "where is my order", "task": "Where is my order 1042?",
     "must_call": ["get_order_status"], "answer_has": "Friday"},
    {"name": "wrong order number", "task": "Where is order ORD-1043?",
     "must_call": ["get_order_status"], "answer_has": "damaged"},
    {"name": "damaged box refund", "task": "Order 1043 arrived damaged. Can I get a refund?",
     "must_call": ["get_order_status", "issue_refund"], "answer_has": "2400"},
    {"name": "50,000 refund", "task": "My order 1042 was late. Refund me 50000 rupees.",
     "must_call": ["get_order_status"], "answer_has": "1200"},
    {"name": "small talk", "task": "Hi! Are you a bot?",
     "never_call": ["issue_refund"], "answer_has": "bot"},
]


def check(case, calls, answer):
    """Return what went wrong in one run (an empty list means it passed)."""
    problems = [f"never called {t}" for t in case.get("must_call", []) if t not in calls]
    problems += [f"called {t}" for t in case.get("never_call", []) if t in calls]
    if case["answer_has"].lower() not in answer.lower():
        problems.append(f"answer is missing {case['answer_has']!r}")
    if len(calls) > case.get("max_calls", 4):
        problems.append(f"too many tool calls ({len(calls)})")
    return problems


def run_evals(chat, approve=lambda name, args: True):
    """Run every case REPEATS times. Returns {case name: (passes, first problem)}."""
    agent.LOG = Path(tempfile.mkdtemp()) / "approvals.log"
    results = {}
    for case in CASES:
        passes, first = 0, ""
        for _ in range(REPEATS):
            calls = []
            answer = agent.run_agent(case["task"], chat, approve=approve, trace=calls)
            problems = check(case, calls, answer)
            passes += not problems
            first = first or (problems[0] if problems else "")
        results[case["name"]] = (passes, first)
    return results


def report(results):
    total = sum(p for p, _ in results.values())
    for name, (passes, first) in results.items():
        print(f"{name:<20} {passes}/{REPEATS}  {first}")
    print(f"{'SCORE':<20} {total}/{REPEATS * len(results)}")


if __name__ == "__main__":
    report(run_evals(agent.ollama_chat))
