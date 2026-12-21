"""AI Agents From Scratch, lesson 1: an agent is a model in a loop that can use tools.

pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...   # keep it out of your code
python agent.py
"""
import ast
import datetime
import operator

import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
MODEL = "claude-sonnet-5-5"
MAX_STEPS = 10

# Tools: plain Python functions


def get_today():
    return datetime.date.today().isoformat()


def days_between(start, end):
    a, b = datetime.date.fromisoformat(start), datetime.date.fromisoformat(end)
    return (b - a).days


OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
       ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(expression):
    def walk(node):  # numbers and + - * / only, never eval()
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("use only numbers and + - * /")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError("use only numbers and + - * /")
    return walk(tree.body)


TOOLS = {"get_today": get_today, "days_between": days_between, "calculate": calculate}

# Tool descriptions: the only part the model sees

TOOL_SPECS = [
    {"name": "get_today", "description": "Today's date as YYYY-MM-DD.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "days_between", "description": "Days from start to end. Dates are YYYY-MM-DD.",
     "input_schema": {"type": "object", "required": ["start", "end"],
                      "properties": {"start": {"type": "string"}, "end": {"type": "string"}}}},
    {"name": "calculate", "description": "Arithmetic with numbers and + - * / only.",
     "input_schema": {"type": "object", "required": ["expression"],
                      "properties": {"expression": {"type": "string"}}}},
]


def run_tool(name, args):
    try:
        return str(TOOLS[name](**args)), False
    except Exception as e:  # send the error back so the model can fix its call
        return f"Error: {e}", True

# The agent loop


def run_agent(task):
    messages = [{"role": "user", "content": task}]
    for step in range(1, MAX_STEPS + 1):
        reply = client.messages.create(model=MODEL, max_tokens=1024,
                                       tools=TOOL_SPECS, messages=messages)
        messages.append({"role": "assistant", "content": reply.content})
        if reply.stop_reason != "tool_use":
            return "".join(b.text for b in reply.content if b.type == "text")
        results = []
        for block in reply.content:
            if block.type == "tool_use":
                output, is_error = run_tool(block.name, block.input)
                print(f"step {step}: {block.name}({block.input}) -> {output}")
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": output, "is_error": is_error})
        messages.append({"role": "user", "content": results})
    return "Stopped: too many steps."


if __name__ == "__main__":
    print(run_agent(input("Task: ")))
