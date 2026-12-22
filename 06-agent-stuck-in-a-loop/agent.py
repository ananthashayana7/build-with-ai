"""AI Agents From Scratch, lesson 3: why agents get stuck in loops, and three guards.

ollama pull qwen3:4b-instruct
pip install ollama
python agent.py
"""
import json
import time

import ollama

MODEL = "qwen3:4b-instruct"
MAX_STEPS = 8         # guard 3: hard limits
MAX_SECONDS = 60
MAX_REPEATS = 2       # guard 2: the same call this many times means stuck

ORDERS = {"1042": ("Priya", "Shipped. Arriving Friday."),
          "1043": ("Arjun", "Packed. Ships tomorrow.")}


# Tools: the docstring is what the model reads
def get_order_status(order_id: str) -> str:
    """Get the delivery status of one order.

    Args:
        order_id: The order number, 4 digits, like 1042
    """
    if order_id not in ORDERS:
        # guard 1: an error that says what to do next
        raise ValueError(f"no order {order_id!r}. Order IDs are 4 digits, like 1042. "
                         "If you only know the customer's name, call find_orders.")
    return ORDERS[order_id][1]


def find_orders(customer: str) -> str:
    """Find the order numbers for a customer.

    Args:
        customer: The customer's first name, like Priya
    """
    ids = [i for i, (name, _) in ORDERS.items() if name.lower() == customer.strip().lower()]
    return ", ".join(ids) or f"No orders for {customer}."


TOOLS = {f.__name__: f for f in (get_order_status, find_orders)}
SYSTEM = "You answer customers' questions about their orders. Use the tools; never guess."


def run_tool(name, args):
    try:
        return str(TOOLS[name](**args))
    except Exception as e:
        return f"Error: {e}"


# The agent loop, with guards 2 and 3
def run_agent(task, chat):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    seen = {}                                 # every call we have already run
    start = time.time()
    for step in range(1, MAX_STEPS + 1):      # never while True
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
            result = run_tool(name, args)
            if seen[key] == MAX_REPEATS:
                result = "You already tried this exact call. Try something different. " + result
            print(f"step {step}: {name}({args}) -> {result[:70]!r}")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return "Stopped: too many steps."


def ollama_chat(messages):
    return ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values()),
                       options={"temperature": 0}).message


if __name__ == "__main__":
    print(run_agent(input("Task: "), ollama_chat))
