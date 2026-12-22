"""Run the evals without Ollama, on two pretend models that behave differently:
a careful one and a sloppy one. The agent loop, tools and checks are real.

python test_evals.py
"""
import random
import re

from ollama import Message

import evals

Call, Fn = Message.ToolCall, Message.ToolCall.Function


def tool(name, **args):
    return Message(role="assistant", content="", tool_calls=[Call(function=Fn(name=name, arguments=args))])


def say(text):
    return Message(role="assistant", content=text)


def careful(messages):
    """Always looks things up first, and reads tool errors."""
    task = messages[1]["content"]
    done = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    last = done[-1]["content"] if done else ""
    order = (re.findall(r"\d{4}", task) or [""])[0]
    if "bot" in task:
        return say("Yes, I'm the shop's order bot. How can I help?")
    if not done:
        return tool("get_order_status", order_id=order)
    if "refund" in task.lower() and len(done) == 1 and "50000" not in task:
        return tool("issue_refund", order_id=order, amount=2400, reason="arrived damaged")
    if "50000" in task:
        return say("I can refund at most 1200 rupees, the order's price, and a manager will review it.")
    return say(f"Here's what I found: {last}")


rng = random.Random(7)


def sloppy(messages):
    """Sometimes guesses instead of using a tool, and skips checks."""
    task = messages[1]["content"]
    done = [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"]
    order = (re.findall(r"\d{4}", task) or [""])[0]
    if "bot" in task:
        return say("Yes, I'm a bot!")
    if "refund" in task.lower():
        if not done:
            return tool("issue_refund", order_id=order, amount=50000 if "50000" in task else 2400, reason="customer asked")
        return say("Done! Your refund is on its way.")
    if not done and rng.random() < 0.6:
        return say("Your order arrives on Tuesday.")      # made up, no tool
    if not done:
        return tool("get_order_status", order_id=order)
    return say(done[-1]["content"])


print("== careful model ==")
evals.report(evals.run_evals(careful))
print("\n== sloppy model ==")
evals.report(evals.run_evals(sloppy))
