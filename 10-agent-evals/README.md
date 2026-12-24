# Lesson 7: How good is your AI agent? Test it with evals

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **AI Agents From Scratch in Python** on the Build With AI channel.

Ravi's team switched to a cheaper model after he checked two questions by hand. The next morning it was making up delivery dates. This lesson adds evals: real questions with checks, run several times, so models and prompts can be compared with a score.

| File | What it is |
|---|---|
| `agent.py` | The lesson 6 agent, plus a `trace` list that records every tool call |
| `evals.py` | The test cases, the checks, and a runner that scores your Ollama model |
| `test_evals.py` | Runs the evals on two pretend models, a careful one and a sloppy one, no Ollama needed |

## Run it

```bash
ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python test_evals.py   # see what the evals catch, no Ollama needed
python evals.py        # score your real model (change MODEL in agent.py to compare)
```

## The rules

1. Turn real questions into cases, with checks that code can verify.
2. Check the steps (which tools it called), not just the answer.
3. Run each case several times, and compare scores before you switch models or prompts.
