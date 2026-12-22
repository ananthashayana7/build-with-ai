"""AI Agents From Scratch, lesson 3: Ravi's first agent, with the loop bug. Don't copy this one.

python buggy_agent.py   (press Ctrl+C if it gets stuck)
"""
import ollama

MODEL = "qwen3:4b-instruct"
ORDERS = {"1042": "Shipped. Arriving Friday.", "1043": "Packed. Ships tomorrow."}


def get_order_status(order_id: str) -> str:
    """Get the delivery status of one order.

    Args:
        order_id: The order number
    """
    return ORDERS[order_id]


TOOLS = {"get_order_status": get_order_status}


def run_tool(name, args):
    try:
        return TOOLS[name](**args)
    except Exception:
        return "Error"             # hole 1: says nothing about what went wrong


def run_agent(task, chat):
    messages = [{"role": "user", "content": task}]
    calls = 0
    while True:                    # hole 3: nothing ever says stop
        reply = chat(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:  # hole 2: no memory of what it already tried
            calls += 1
            name, args = call.function.name, dict(call.function.arguments)
            result = run_tool(name, args)
            print(f"call {calls}: {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_name": name, "content": result})


def ollama_chat(messages):
    return ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values()),
                       options={"temperature": 0}).message


if __name__ == "__main__":
    print(run_agent(input("Task: "), ollama_chat))
