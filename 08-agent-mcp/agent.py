"""AI Agents From Scratch, lesson 5: use another team's tools with MCP.

ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python agent.py
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "qwen3:4b-instruct"
MAX_STEPS, MAX_SECONDS, MAX_REPEATS = 8, 60, 2    # the guards from lesson 3

# How to start the shipping team's MCP server
SERVER = StdioServerParameters(command=sys.executable,
                               args=[str(Path(__file__).parent / "shipping_server.py")])

ORDERS = {"1042": "Shipped. Arriving Friday.", "1043": "Packed. Ships tomorrow."}


def get_order_status(order_id: str) -> str:
    """Get the order status from our own shop system.

    Args:
        order_id: The order number, 4 digits, like 1042
    """
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id!r}. Order IDs are 4 digits, like 1042.")
    return ORDERS[order_id]


LOCAL = {"get_order_status": get_order_status}    # Ravi's own tool
SYSTEM = "You answer customers' questions about their orders and deliveries. Use the tools; never guess."


def to_ollama(tool):
    """Turn an MCP tool into the format Ollama expects."""
    return {"type": "function", "function": {
        "name": tool.name, "description": tool.description, "parameters": tool.input_schema}}


async def run_tool(session, mcp_names, name, args):
    try:
        if name in mcp_names:                     # the shipping team's tool: ask their server
            result = await session.call_tool(name, args)
            text = " ".join(c.text for c in result.content if c.type == "text")
            return text if not result.is_error or text.startswith("Error") else f"Error: {text}"
        return str(LOCAL[name](**args))
    except Exception as e:
        return f"Error: {e}"


async def run_agent(task, chat):
    async with stdio_client(SERVER) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            mcp_names = [t.name for t in mcp_tools]
            tools = list(LOCAL.values()) + [to_ollama(t) for t in mcp_tools]
            print("tools:", ", ".join(list(LOCAL) + mcp_names))

            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
            seen, start = {}, time.time()
            for step in range(1, MAX_STEPS + 1):
                if time.time() - start > MAX_SECONDS:
                    return "Stopped: out of time."
                reply = chat(messages, tools)
                messages.append(reply)
                if not reply.tool_calls:
                    return reply.content
                for call in reply.tool_calls:
                    name, args = call.function.name, dict(call.function.arguments)
                    key = name + json.dumps(args, sort_keys=True)
                    seen[key] = seen.get(key, 0) + 1
                    if seen[key] > MAX_REPEATS:
                        return f"Stopped: stuck repeating {name}({args})."
                    result = await run_tool(session, mcp_names, name, args)
                    print(f"step {step}: {name}({args}) -> {result[:110]!r}")
                    messages.append({"role": "tool", "tool_name": name, "content": result})
            return "Stopped: too many steps."


def ollama_chat(messages, tools):
    return ollama.chat(model=MODEL, messages=messages, tools=tools, options={"temperature": 0}).message


if __name__ == "__main__":
    print(asyncio.run(run_agent(input("Task: "), ollama_chat)))
