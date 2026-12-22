"""Check the MCP connection without Ollama. The shipping server and the MCP calls are real;
a pretend model makes the model's moves.

python test_mcp.py
"""
import asyncio

from ollama import Message

import agent

Call, Fn = Message.ToolCall, Message.ToolCall.Function


def model(*calls, answer):
    plan = list(calls)

    def chat(messages, tools):
        if plan:
            name, args = plan.pop(0)
            return Message(role="assistant", content="", tool_calls=[Call(function=Fn(name=name, arguments=args))])
        return Message(role="assistant", content=answer)
    return chat


print("== where is my package? ==")
answer = asyncio.run(agent.run_agent(
    "Where is my package for order 1042, and can it come in the evening?",
    model(("track_package", {"order_id": "1042"}), ("delivery_slots", {"city": "Bengaluru"}),
          answer="It's out for delivery from the Bengaluru hub and arrives today by 7 PM, "
                 "in the evening slot (4 to 8).")))
print(answer)

print("\n== a wrong order number ==")
print(asyncio.run(agent.run_agent(
    "Track ORD-1042",
    model(("track_package", {"order_id": "ORD-1042"}), ("track_package", {"order_id": "1042"}),
          answer="It's out for delivery and arrives today by 7 PM."))))

print("\n== our own tool and theirs, side by side ==")
print(asyncio.run(agent.run_agent(
    "Is order 1043 shipped, and where is it?",
    model(("get_order_status", {"order_id": "1043"}), ("track_package", {"order_id": "1043"}),
          answer="It's packed at the Pune warehouse and arrives Thursday."))))
print("\nMCP works")
