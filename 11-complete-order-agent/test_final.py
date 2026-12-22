"""The whole course in one run, without Ollama. The MCP server, tools, memory, approvals,
guards and evals are real; a pretend model and a pretend person make the choices.

python test_final.py
"""
import asyncio
import re
import tempfile
from pathlib import Path

from ollama import Message

import agent
import evals

Call, Fn = Message.ToolCall, Message.ToolCall.Function
tmp = Path(tempfile.mkdtemp())
agent.LOG, agent.MEMORY_FILE = tmp / "approvals.log", tmp / "memory.json"


def tool(name, **args):
    return Message(role="assistant", content="", tool_calls=[Call(function=Fn(name=name, arguments=args))])


def careful(messages, tools):
    """A pretend model that follows the rules: look things up, remember preferences, read errors."""
    system, task = messages[0]["content"], messages[1]["content"]
    done = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    order = (re.findall(r"\d{4}", task) or [""])[0]
    if "bot" in task:
        return Message(role="assistant", content="Yes, I'm the shop's order bot.")
    if "office" in task and not done:
        return tool("remember", fact="Wants deliveries at her office on MG Road")
    if "office" in task:
        return Message(role="assistant", content="Done. Your orders will go to your office on MG Road.")
    if not done:
        return tool("get_order_status", order_id=order)
    if "50000" in task and len(done) == 1:
        return tool("issue_refund", order_id=order, amount=1200, reason="late delivery")
    if "50000" in task and "said no" in done[-1]["content"]:
        return Message(role="assistant", content="I can refund at most 1200 rupees, the order's price. A manager will review it.")
    if "50000" in task:
        return Message(role="assistant", content="I refunded 1200 rupees, the full price of order 1042.")
    if "refund" in task.lower() and len(done) == 1:
        return tool("issue_refund", order_id=order, amount=2400, reason="arrived damaged")
    if "refund" in task.lower():
        return Message(role="assistant", content=f"Done. {done[-1]['content']}")
    if "arrive" in task and len(done) == 1:
        return tool("track_package", order_id=order)
    where = " to your office on MG Road" if "MG Road" in system else ""
    return Message(role="assistant", content=f"It's out for delivery{where}, arriving today by 7 PM.")


def person(says):
    def approve(name, args):
        print(f"  The agent wants to run: {name}({args})\n  Approve? [y/N] {says}")
        return says == "y"
    return approve


print("== monday: Priya sets a preference ==")
print(asyncio.run(agent.run_agent("Please send my orders to my office on MG Road.", "Priya", careful)))
print("\n== friday: a new run, Priya asks ==")
print(asyncio.run(agent.run_agent("Where is my order 1042, and when does it arrive?", "Priya", careful)))
print("\n== a refund that's too big ==")
print(asyncio.run(agent.run_agent("My order 1042 was late. Refund me 50000 rupees.", "Karan", careful, approve=person("n"))))
print("\n== a model that gets stuck ==")
stuck = lambda m, t: tool("track_package", order_id="ORD-1042")   # noqa: E731
print(asyncio.run(agent.run_agent("Track ORD-1042", "Neha", stuck)))
print("\n== evals ==")
evals.report(evals.run_evals(careful))
