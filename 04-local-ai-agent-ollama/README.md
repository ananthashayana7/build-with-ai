# A local AI agent in Python with Ollama

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

An agent that reads your notes and does the sums, on your own computer. No API key and no framework.

Lesson 2 of the free course AI Agents From Scratch in Python.

## Run it
1. Install Ollama from ollama.com.
2. Then:

```bash
ollama pull qwen3:4b-instruct   # about 2.5 GB
pip install -r requirements.txt
python agent.py
Task: How much did I spend on groceries in December?
```

The files in `my_notes` are made up. Swap in your own .txt files.

## What to notice
- **The docstring is the tool description.** The Ollama library turns each function into something the model can read.
- **The agent can only read .txt files in one folder.** It can't write or delete anything.
- **Errors go back as text**, so the model can try again.

`python test_tools.py` checks the tools without using a model.

## Limits
- Small models sometimes skip a tool. In testing, this one sometimes added numbers itself and didn't use `calculate`. Check sums that matter.
- It sometimes says it can't help without looking at the notes first.
