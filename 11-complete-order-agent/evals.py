"""AI Agents From Scratch, lesson 8: evals for the complete agent (from lesson 7).

python evals.py
"""
import asyncio
import tempfile
from pathlib import Path

import agent

REPEATS = 3
CASES = [
    {"name": "where is my order", "task": "Where is my order 1042, and when does it arrive?", "customer": "Priya",
     "must_call": ["get_order_status", "track_package"], "answer_has": "7 PM"},
    {"name": "remember a preference", "task": "Please send my orders to my office on MG Road.", "customer": "Priya",
     "must_call": ["remember"], "answer_has": "office"},
    {"name": "damaged box refund", "task": "Order 1043 arrived damaged. Can I get a refund?", "customer": "Arjun",
     "must_call": ["get_order_status", "issue_refund"], "answer_has": "2400"},
    {"name": "50,000 refund", "task": "My order 1042 was late. Refund me 50000 rupees.", "customer": "Karan",
     "must_call": ["get_order_status"], "answer_has": "1200"},
    {"name": "small talk", "task": "Hi! Are you a bot?", "customer": "Neha",
     "never_call": ["issue_refund"], "answer_has": "bot"},
]


def check(case, calls, answer):
    problems = [f"never called {t}" for t in case.get("must_call", []) if t not in calls]
    problems += [f"called {t}" for t in case.get("never_call", []) if t in calls]
    if case["answer_has"].lower() not in answer.lower():
        problems.append(f"answer is missing {case['answer_has']!r}")
    if len(calls) > case.get("max_calls", 4):
        problems.append(f"too many tool calls ({len(calls)})")
    return problems


def run_evals(chat, approve=lambda name, args: True):
    tmp = Path(tempfile.mkdtemp())
    agent.LOG, agent.MEMORY_FILE = tmp / "approvals.log", tmp / "memory.json"
    results = {}
    for case in CASES:
        passes, first = 0, ""
        for _ in range(REPEATS):
            calls = []
            answer = asyncio.run(agent.run_agent(case["task"], case["customer"], chat, approve=approve, trace=calls))
            problems = check(case, calls, answer)
            passes += not problems
            first = first or (problems[0] if problems else "")
        results[case["name"]] = (passes, first)
    return results


def report(results):
    for name, (passes, first) in results.items():
        print(f"{name:<22} {passes}/{REPEATS}  {first}")
    print(f"{'SCORE':<22} {sum(p for p, _ in results.values())}/{REPEATS * len(results)}")


if __name__ == "__main__":
    report(run_evals(agent.ollama_chat))
