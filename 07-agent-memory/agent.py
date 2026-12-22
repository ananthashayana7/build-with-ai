"""AI Agents From Scratch, lesson 4: give your agent a memory that lasts.

ollama pull qwen3:4b-instruct
pip install ollama
python agent.py
"""
import json
import re
import time
from pathlib import Path

import ollama

MODEL = "qwen3:4b-instruct"
MAX_STEPS, MAX_SECONDS, MAX_REPEATS = 8, 60, 2    # the guards from lesson 3
MEMORY_FILE = Path(__file__).parent / "memory.json"
MAX_FACTS = 5                                     # keep memory small
SECRET = re.compile(r"password|otp|\bpin\b|\d{6,}", re.IGNORECASE)

ORDERS = {"1042": ("Priya", "Shipped. Arriving Friday."),
          "1043": ("Arjun", "Packed. Ships tomorrow.")}
customer = ""                                     # who the agent is talking to


def load_memory() -> dict:
    return json.loads(MEMORY_FILE.read_text()) if MEMORY_FILE.exists() else {}


# Tools: the docstring is what the model reads
def remember(fact: str) -> str:
    """Save one short fact about this customer for next time, like where they want deliveries.

    Args:
        fact: One short sentence, like "Wants deliveries at her office on MG Road"
    """
    if SECRET.search(fact):
        raise ValueError("never save passwords, codes or long numbers. Save preferences only.")
    memory = load_memory()
    facts = [f for f in memory.get(customer, []) if f != fact] + [fact]
    memory[customer] = facts[-MAX_FACTS:]         # only the newest facts stay
    MEMORY_FILE.write_text(json.dumps(memory, indent=2))
    return "Saved."


def get_order_status(order_id: str) -> str:
    """Get the delivery status of one order.

    Args:
        order_id: The order number, 4 digits, like 1042
    """
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id!r}. Order IDs are 4 digits, like 1042. "
                         "If you only know the customer's name, call find_orders.")
    return ORDERS[order_id][1]


def find_orders(name: str) -> str:
    """Find the order numbers for a customer.

    Args:
        name: The customer's first name, like Priya
    """
    ids = [i for i, (who, _) in ORDERS.items() if who.lower() == name.strip().lower()]
    return ", ".join(ids) or f"No orders for {name}."


TOOLS = {f.__name__: f for f in (remember, get_order_status, find_orders)}
SYSTEM = ("You answer customers' questions about their orders. Use the tools; never guess. "
          "When the customer tells you a lasting preference, save it with remember.")


def run_tool(name, args):
    try:
        return str(TOOLS[name](**args))
    except Exception as e:
        return f"Error: {e}"


def run_agent(task, name, chat):
    global customer
    customer = name.strip().lower()
    facts = load_memory().get(customer, [])       # long-term memory, loaded at the start
    known = "\n".join("- " + f for f in facts) or "- nothing yet"
    system = f"{SYSTEM}\nCustomer: {name}\nWhat you remember about them:\n{known}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    seen, start = {}, time.time()
    for step in range(1, MAX_STEPS + 1):
        if time.time() - start > MAX_SECONDS:
            return "Stopped: out of time."
        reply = chat(messages)
        messages.append(reply)                    # short-term memory: gone when we return
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            tool, args = call.function.name, dict(call.function.arguments)
            key = tool + json.dumps(args, sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > MAX_REPEATS:
                return f"Stopped: stuck repeating {tool}({args})."
            result = run_tool(tool, args)
            if seen[key] == MAX_REPEATS:
                result = "You already tried this exact call. Try something different. " + result
            print(f"step {step}: {tool}({args}) -> {result[:70]!r}")
            messages.append({"role": "tool", "tool_name": tool, "content": result})
    return "Stopped: too many steps."


def ollama_chat(messages):
    return ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values()),
                       options={"temperature": 0}).message


if __name__ == "__main__":
    name = input("Your name: ")
    print(run_agent(input("Task: "), name, ollama_chat))
