"""Check the guards without Ollama: a pretend model replays tool calls through the real loop.

python test_guards.py
"""
from ollama import Message

import agent
import buggy_agent

Call, Fn = Message.ToolCall, Message.ToolCall.Function


def model(*steps):
    """A pretend model that makes these tool calls in order, then gives a final answer."""
    plan = list(steps)

    def chat(messages):
        if not plan:
            return Message(role="assistant", content="Your order 1042 has shipped and arrives Friday.")
        name, args = plan.pop(0)
        return Message(role="assistant", content="", tool_calls=[Call(function=Fn(name=name, arguments=args))])
    return chat


def stubborn(limit=None):
    """A pretend model that repeats the same wrong call forever (or until limit, like pressing Ctrl+C)."""
    n = [0]

    def chat(messages):
        n[0] += 1
        if limit and n[0] > limit:
            raise KeyboardInterrupt
        return Message(role="assistant", content="", tool_calls=[
            Call(function=Fn(name="get_order_status", arguments={"order_id": "ORD-1042"}))])
    return chat


TASK = "Hi, I'm Priya. Where is my order ORD-1042?"

print("== buggy agent, stubborn model ==")
try:
    buggy_agent.run_agent(TASK, stubborn(limit=47))
except KeyboardInterrupt:
    print("^C KeyboardInterrupt")

print("\n== fixed agent, model reads the error ==")
answer = agent.run_agent(TASK, model(("get_order_status", {"order_id": "ORD-1042"}),
                                     ("get_order_status", {"order_id": "1042"})))
print(answer)
assert "Friday" in answer

print("\n== fixed agent, model only knows the name ==")
answer = agent.run_agent("Where is Priya's order?", model(("find_orders", {"customer": "Priya"}),
                                                           ("get_order_status", {"order_id": "1042"})))
print(answer)

print("\n== fixed agent, stubborn model ==")
answer = agent.run_agent(TASK, stubborn())
print(answer)
assert answer.startswith("Stopped: stuck")

print("\n== fixed agent, a model that never stops (new call every time) ==")
n = iter(range(1000, 2000))
endless = lambda m: Message(role="assistant", content="", tool_calls=[
    Call(function=Fn(name="get_order_status", arguments={"order_id": str(next(n))}))])
answer = agent.run_agent(TASK, endless)
print(answer)
assert answer == "Stopped: too many steps."
print("\nall guards work")
