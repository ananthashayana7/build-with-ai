"""Check the memory without Ollama: a pretend model replays tool calls through the real loop.

python test_memory.py
"""
import json
import tempfile
from pathlib import Path

from ollama import Message

import agent

Call, Fn = Message.ToolCall, Message.ToolCall.Function
agent.MEMORY_FILE = Path(tempfile.mkdtemp()) / "memory.json"   # don't touch your real memory


def model(*calls, answer):
    """A pretend model: makes these tool calls, then answers. answer(system prompt) -> text."""
    plan = list(calls)

    def chat(messages):
        if plan:
            name, args = plan.pop(0)
            return Message(role="assistant", content="", tool_calls=[Call(function=Fn(name=name, arguments=args))])
        return Message(role="assistant", content=answer(messages[0]["content"]))
    return chat


def where_to(system):
    """Answers only from what the real code put in the system prompt."""
    return ("Your order goes to your office on MG Road." if "MG Road" in system
            else "I don't have a delivery preference for you.")


print("== run 1 (10:02 AM) ==")
print(agent.run_agent("Please send my orders to my office on MG Road.", "Priya",
                      model(("remember", {"fact": "Wants deliveries at her office on MG Road"}),
                            answer=lambda s: "Done. I'll remember that.")))

print("\n$ cat memory.json")
print(agent.MEMORY_FILE.read_text())

print("== run 2 (4:15 PM, a new program) ==")
answer = agent.run_agent("Where is my order going?", "Priya", model(answer=where_to))
print(answer)
assert "MG Road" in answer

print("\n== another customer ==")
answer = agent.run_agent("Where is my order going?", "Arjun", model(answer=where_to))
print(answer)
assert "MG Road" not in answer

print("\n== a secret ==")
print(agent.run_agent("Remember my password is tiger123", "Priya",
                      model(("remember", {"fact": "Password is tiger123"}),
                            answer=lambda s: "Sorry, I can't save passwords.")))
assert "tiger" not in agent.MEMORY_FILE.read_text()

print("\n== memory stays small ==")
for i in range(1, 8):
    agent.run_agent("note", "Meera", model(("remember", {"fact": f"Preference {i}"}), answer=lambda s: "ok"))
print(json.loads(agent.MEMORY_FILE.read_text())["meera"])
assert json.loads(agent.MEMORY_FILE.read_text())["meera"] == [f"Preference {i}" for i in range(3, 8)]
print("\nmemory works")
