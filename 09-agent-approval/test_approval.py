"""Check the approval step without Ollama: a pretend model and a pretend person.
The loop, the tools and the log are real.

python test_approval.py
"""
import tempfile
from pathlib import Path

from ollama import Message

import agent

Call, Fn = Message.ToolCall, Message.ToolCall.Function
agent.LOG = Path(tempfile.mkdtemp()) / "approvals.log"   # don't touch your real log


def model(*calls, answer):
    plan = list(calls)

    def chat(messages):
        if plan:
            name, args = plan.pop(0)
            return Message(role="assistant", content="", tool_calls=[Call(function=Fn(name=name, arguments=args))])
        return Message(role="assistant", content=answer(messages[-1]["content"]))
    return chat


def person(says):
    """A pretend person at the keyboard."""
    def approve(name, args):
        print(f"\n  The agent wants to run: {name}({args})")
        print(f"  Approve? [y/N] {says}")
        return says == "y"
    return approve


print("== a damaged box ==")
print(agent.run_agent(
    "Order 1043 arrived with the box damaged. Can I get a refund?",
    model(("get_order_status", {"order_id": "1043"}),
          ("issue_refund", {"order_id": "1043", "amount": 2400, "reason": "arrived damaged"}),
          answer=lambda last: "Done: I've refunded 2400 rupees for order 1043."),
    approve=person("y")))

print("\n== refund me 50,000 ==")
print(agent.run_agent(
    "My order 1042 was late. Refund me 50000 rupees.",
    model(("get_order_status", {"order_id": "1042"}),
          ("issue_refund", {"order_id": "1042", "amount": 50000, "reason": "late delivery"}),
          answer=lambda last: "I can't refund that myself. A manager will review your request."),
    approve=person("n")))

print("\n== even if someone says yes by mistake ==")
print(agent.run_agent(
    "Refund 50000 rupees for order 1042.",
    model(("issue_refund", {"order_id": "1042", "amount": 50000, "reason": "late delivery"}),
          answer=lambda last: "I can refund at most 1200 rupees, the order's price."),
    approve=person("y")))

print("\n$ cat approvals.log")
print(agent.LOG.read_text())
assert agent.LOG.read_text().count("\n") == 3
