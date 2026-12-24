# Lesson 3: Why AI agents get stuck in loops (and 3 guards that fix it)

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **AI Agents From Scratch in Python** on the Build With AI channel.

Ravi's order-tracking agent called the same tool with the same wrong order number 47 times. This folder has his buggy agent and the fixed one.

| File | What it is |
|---|---|
| `buggy_agent.py` | The agent with the loop bug: a vague `"Error"`, no memory of past calls, and `while True` |
| `agent.py` | The fixed agent with three guards |
| `test_guards.py` | Checks the guards without Ollama, using a pretend model |

## The three guards

1. **Errors that say what to do next.** `"Error"` makes a model try the same thing again. `"Order IDs are 4 digits, like 1042"` tells it how to fix the call.
2. **A repeat detector.** The loop remembers every call. The second identical call gets a warning; the third stops the agent.
3. **Hard limits.** A step limit and a time limit, never `while True`.

## Run it

```bash
ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python agent.py
python test_guards.py   # no Ollama needed
```

Small local models can take different steps each run. The guards are there for exactly that.
