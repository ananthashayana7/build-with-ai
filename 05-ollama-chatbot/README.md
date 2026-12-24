# An offline chatbot in Python with Ollama

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

A chatbot on your own computer in about 50 lines. It remembers the chat, prints answers as they're written, and has a personality you can change. No API key, and it works offline after the download.

## Run it
1. Install Ollama from ollama.com.
2. Then:

```bash
ollama pull qwen3:4b-instruct   # about 2.5 GB
pip install -r requirements.txt
python chatbot.py
```

Type `/new` to start again or `/quit` to leave.

## Try this
- **Break its memory:** in `reply`, change `messages=trim(history)` to `messages=[history[0], history[-1]]`. Tell it your name, then ask for it.
- **Make it forget slowly:** set `MAX_MESSAGES = 3`.
- **Change who it is:** rewrite `PERSONALITY`.

`python test_chatbot.py` checks the memory code without using a model.

## Limits
- The chat is lost when you close the program.
- It has no internet access and can be wrong. Check anything important.
- A small model sometimes ignores part of `PERSONALITY`, such as "No emojis".
