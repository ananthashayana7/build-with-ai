"""AI Agents From Scratch, lesson 8 (final): the complete order agent.

Everything from the course, in one agent:
  lesson 2  a local model with Ollama
  lesson 3  loop guards: helpful errors, a repeat detector, hard limits
  lesson 4  long-term memory in a JSON file
  lesson 5  the shipping team's tools over MCP
  lesson 6  a person approves risky tools
  lesson 7  evals, in evals.py

ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python agent.py
"""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).parent
MODEL = "qwen3:4b-instruct"                                        # lesson 2
MAX_STEPS, MAX_SECONDS, MAX_REPEATS = 8, 60, 2                     # lesson 3
MEMORY_FILE, MAX_FACTS = HERE / "memory.json", 5                   # lesson 4
SECRET = re.compile(r"password|otp|\bpin\b|\d{6,}", re.IGNORECASE)
SERVER = StdioServerParameters(command=sys.executable, args=[str(HERE / "shipping_server.py")])   # lesson 5
NEEDS_APPROVAL, LOG = {"issue_refund"}, HERE / "approvals.log"     # lesson 6

ORDERS = {"1042": ("Shipped, arriving Friday", 1200), "1043": ("Delivered, box damaged", 2400)}
customer = ""


def load_memory() -> dict:
    return json.loads(MEMORY_FILE.read_text()) if MEMORY_FILE.exists() else {}


# Ravi's own tools (the shipping tools come from the MCP server)
def remember(fact: str) -> str:
    """Save one short fact about this customer for next time, like where they want deliveries.

    Args:
        fact: One short sentence, like "Wants deliveries at her office on MG Road"
    """
    if SECRET.search(fact):
        raise ValueError("never save passwords, codes or long numbers. Save preferences only.")
    memory = load_memory()
    memory[customer] = ([f for f in memory.get(customer, []) if f != fact] + [fact])[-MAX_FACTS:]
    MEMORY_FILE.write_text(json.dumps(memory, indent=2))
    return "Saved."


def get_order_status(order_id: str) -> str:
    """Get an order's status and price from our shop.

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
    if not 0 < int(amount) <= price:
        raise ValueError(f"a refund must be between 1 and {price} rupees, the order's price.")
    return f"Refunded {amount} rupees for order {order_id}."


LOCAL = {f.__name__: f for f in (remember, get_order_status, issue_refund)}
SYSTEM = ("You help customers with their orders and deliveries. Use the tools; never guess. "
          "Check an order before you refund it. Save lasting preferences with remember.")


def ask_human(name, args):
    print(f"\n  The agent wants to run: {name}({args})")
    return input("  Approve? [y/N] ").strip().lower() == "y"


def to_ollama(tool):
    return {"type": "function", "function": {
        "name": tool.name, "description": tool.description, "parameters": tool.input_schema}}


async def run_tool(session, mcp_names, name, args, approve):
    if name in NEEDS_APPROVAL:                                     # lesson 6: ask first
        ok = approve(name, args)
        with LOG.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "tool": name,
                                "args": args, "approved": ok}) + "\n")
        if not ok:
            return "Error: a person said no. Tell the customer a manager will review it."
    try:
        if name in mcp_names:                                      # lesson 5: their tools
            result = await session.call_tool(name, args)
            text = " ".join(c.text for c in result.content if c.type == "text")
            return text if not result.is_error or text.startswith("Error") else f"Error: {text}"
        return str(LOCAL[name](**args))
    except Exception as e:                                         # lesson 3: helpful errors
        return f"Error: {e}"


async def run_agent(task, name, chat, approve=ask_human, trace=None):
    global customer
    customer = name.strip().lower()
    facts = load_memory().get(customer, [])                        # lesson 4: load memory
    known = "\n".join("- " + f for f in facts) or "- nothing yet"
    system = f"{SYSTEM}\nCustomer: {name}\nWhat you remember about them:\n{known}"
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            mcp_names = [t.name for t in mcp_tools]
            tools = list(LOCAL.values()) + [to_ollama(t) for t in mcp_tools]
            messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
            seen, start = {}, time.time()
            for step in range(1, MAX_STEPS + 1):                   # lesson 3: hard limits
                if time.time() - start > MAX_SECONDS:
                    return "Stopped: out of time."
                reply = chat(messages, tools)
                messages.append(reply)
                if not reply.tool_calls:
                    return reply.content
                for call in reply.tool_calls:
                    tool, args = call.function.name, dict(call.function.arguments)
                    key = tool + json.dumps(args, sort_keys=True)
                    seen[key] = seen.get(key, 0) + 1                # lesson 3: repeat detector
                    if seen[key] > MAX_REPEATS:
                        return f"Stopped: stuck repeating {tool}({args})."
                    if trace is not None:
                        trace.append(tool)                         # lesson 7: for evals
                    result = await run_tool(session, mcp_names, tool, args, approve)
                    if seen[key] == MAX_REPEATS:
                        result = "You already tried this exact call. Try something different. " + result
                    if trace is None:
                        print(f"step {step}: {tool}({args}) -> {result[:80]!r}")
                    messages.append({"role": "tool", "tool_name": tool, "content": result})
            return "Stopped: too many steps."


def ollama_chat(messages, tools):
    return ollama.chat(model=MODEL, messages=messages, tools=tools, options={"temperature": 0}).message


if __name__ == "__main__":
    name = input("Your name: ")
    print(asyncio.run(run_agent(input("Task: "), name, ollama_chat)))
