# Lesson 4: Give your AI agent a memory that lasts

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **AI Agents From Scratch in Python** on the Build With AI channel.

Ravi's order agent forgot what Priya told it in the morning. Every run started from nothing, because the messages list only lives while the program runs. This lesson adds long-term memory with a JSON file.

| File | What it is |
|---|---|
| `agent.py` | The lesson 3 agent (with its loop guards) plus long-term memory |
| `test_memory.py` | Checks the memory without Ollama, using a pretend model |

## How the memory works

1. **A `remember` tool.** The model calls it when a customer says something worth keeping. It saves one short fact to `memory.json`, under that customer's name.
2. **Load it at the start.** Every run reads that customer's facts and puts them in the system prompt.
3. **Small and safe.** Only the newest 5 facts are kept, and the tool refuses passwords, codes and long numbers.

## Run it

```bash
ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python agent.py
python test_memory.py   # no Ollama needed
```

`memory.json` appears next to `agent.py` after the first fact is saved. Delete it to make the agent forget everything.
