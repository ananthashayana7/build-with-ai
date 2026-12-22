"""AI Agents From Scratch, lesson 2: an agent that runs on your own computer.

ollama pull qwen3:4b-instruct
pip install ollama
python agent.py
"""
import ast
import operator
from pathlib import Path

import ollama

MODEL = "qwen3:4b-instruct"
NOTES = Path(__file__).parent / "my_notes"   # the only folder the agent can read
MAX_STEPS = 10


# Tools: the docstring is what the model reads, so write it carefully
def list_notes() -> str:
    """List the names of all the user's note files."""
    return ", ".join(sorted(p.name for p in NOTES.glob("*.txt"))) or "No notes found."


def read_note(name: str) -> str:
    """Read one note file.

    Args:
        name: The exact file name from list_notes, like groceries.txt
    """
    path = (NOTES / name).resolve()
    if path.parent != NOTES.resolve() or path.suffix != ".txt":
        raise ValueError("only .txt files in the notes folder can be read")
    return path.read_text(encoding="utf-8")


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(expression: str) -> str:
    """Do arithmetic. Always use this for sums, never add numbers yourself.

    Args:
        expression: Numbers with + - * / and brackets, like 120 + 45.5
    """
    def walk(node):   # numbers and + - * / only, never eval()
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("use only numbers and + - * /")
    return str(walk(ast.parse(expression, mode="eval").body))


TOOLS = {f.__name__: f for f in (list_notes, read_note, calculate)}

SYSTEM = (
    "You help the user with their notes. Use the tools to find facts; never guess. "
    "Look at the list of notes first, then read every note that could matter. "
    "Finish with a short answer."
)


def run_tool(name, args):
    try:
        return str(TOOLS[name](**args))
    except Exception as e:   # send the error back so the model can fix its call
        return f"Error: {e}"


# The agent loop: the same idea as lesson 1, with a local model
def run_agent(task):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for step in range(1, MAX_STEPS + 1):
        reply = ollama.chat(model=MODEL, messages=messages, tools=list(TOOLS.values()),
                            options={"temperature": 0, "num_ctx": 8192}).message
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            name, args = call.function.name, dict(call.function.arguments)
            result = run_tool(name, args)
            print(f"step {step}: {name}({args}) -> {result[:70]!r}")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return "Stopped: too many steps."


if __name__ == "__main__":
    print(run_agent(input("Task: ")))
