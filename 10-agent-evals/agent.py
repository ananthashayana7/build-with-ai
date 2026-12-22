"""AI Agents From Scratch, lesson 7: the agent from lesson 6, ready to be tested.

ollama pull qwen3:4b-instruct
pip install ollama
python agent.py
"""
import json
import time
from pathlib import Path

import ollama

MODEL = "qwen3:4b-instruct"
MAX_STEPS, MAX_SECONDS, MAX_REPEATS = 8, 60, 2    # the guards from lesson 3
NEEDS_APPROVAL = {"issue_refund"}                 # tools that spend money, send messages or delete things
LOG = Path(__file__).parent / "approvals.log"

ORDERS = {"1042": ("Shipped, arriving Friday", 1200), "1043": ("Delivered, box damaged", 2400)}   # status, price in rupees


# Tools: the docstring is what the model reads
def get_order_status(order_id: str) -> str:
    """Get an order's status and price.

    Args:
        order_id: The order number, 4 digits, like 1042
    """
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id!r}. Order IDs are 4 digits, like 1042.")
    status, price = ORDERS[order_id]
    return f"{status}. Price: {price} rupees."


def issue_refund(order_id: str, amount: int, reason: str) -> str:
    """Give money back to a customer. A person must approve every refund.

    Args:
        order_id: The order number, 4 digits, like 1042
        amount: Rupees to refund, never more than the order's price
        reason: Why, in a few words, like "arrived damaged"
    """
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id!r}.")
    price = ORDERS[order_id][1]
    if not 0 < int(amount) <= price:             # a second guard, inside the tool
        raise ValueError(f"a refund must be between 1 and {price} rupees, the order's price.")
    return f"Refunded {amount} rupees for order {order_id}."


TOOLS = {f.__name__: f for f in (get_order_status, issue_refund)}
SYSTEM = ("You help customers with their orders. Use the tools; never guess. "
          "Check an order before you refund it.")


def ask_human(name, args):
    """Show a person exactly what the agent wants to do, and wait for yes or no."""
    print(f"\n  The agent wants to run: {name}({args})")
    return input("  Approve? [y/N] ").strip().lower() == "y"


def run_tool(name, args, approve):
    if name in NEEDS_APPROVAL:
        ok = approve(name, args)
        with LOG.open("a") as f:                  # every decision is written down
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "tool": name,
                                "args": args, "approved": ok}) + "\n")
        if not ok:
            return ("Error: a person said no to this action. Tell the customer a manager "
                    "will review it, and don't try it again.")
    try:
        return str(TOOLS[name](**args))
    except Exception as e:
        return f"Error: {e}"


def run_agent(task, chat, approve=ask_human, trace=None):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    seen, start = {}, time.time()
    for step in range(1, MAX_STEPS + 1):
        if time.time() - start > MAX_SECONDS:
            return "Stopped: out of time."
        reply = chat(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            name, args = call.function.name, dict(call.function.arguments)
            key = name + json.dumps(args, sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > MAX_REPEATS:
                return f"Stopped: stuck repeating {name}({args})."
            if trace is not None:
                trace.append(name)                # remember every tool call, for tests
            result = run_tool(name, args, approve)
            if trace is None:
                print(f"step {step}: {name}({args}) -> {result[:80]!r}")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return "Stopped: too many steps."


def ollama_chat(messages):
    return ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values()),
                       options={"temperature": 0}).message


if __name__ == "__main__":
    print(run_agent(input("Task: "), ollama_chat))
