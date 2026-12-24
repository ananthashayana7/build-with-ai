# Lesson 8: Build the complete AI agent (the course finale)

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **AI Agents From Scratch in Python** on the Build With AI channel.

Ravi's shop has a big sale on Friday, and his fixes live in five separate folders. This lesson puts everything from the course into one agent that runs on your own computer.

| Lesson | What it adds | Where it is in `agent.py` |
|---|---|---|
| 2 | A local model with Ollama, calling tools in a loop | `run_agent`, `ollama_chat` |
| 3 | Helpful errors, a repeat detector and hard limits | `MAX_STEPS`, `seen`, `run_tool` |
| 4 | Long-term memory in `memory.json`, with no secrets | `remember`, `load_memory` |
| 5 | The shipping team's tools over MCP | `shipping_server.py`, `session.call_tool` |
| 6 | A person approves every refund, and it's logged | `NEEDS_APPROVAL`, `ask_human`, `approvals.log` |
| 7 | Evals that score the agent before you ship a change | `evals.py` |

| File | What it is |
|---|---|
| `agent.py` | The complete agent |
| `shipping_server.py` | The shipping team's MCP server (from lesson 5) |
| `evals.py` | The test cases and checks (from lesson 7), for the complete agent |
| `test_final.py` | The whole course in one run, with a pretend model, no Ollama needed |

## Run it

```bash
ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python test_final.py   # memory, MCP, approvals, guards and evals, no Ollama needed
python agent.py        # talk to the real agent
python evals.py        # score your real model
```

In `test_final.py` the MCP server, tools, memory, approvals, guards and evals are real. A pretend model and a pretend person make the choices, so it runs anywhere.
