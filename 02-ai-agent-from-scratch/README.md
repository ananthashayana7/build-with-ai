# An AI agent from scratch: a model in a loop that can use tools

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

No framework. One file, 66 lines of real code: three tools (today's date, days between two dates, a safe calculator), their descriptions for the model, and the agent loop.

Lesson 1 of the free course AI Agents From Scratch in Python.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here   # never put the key in the code
python agent.py
Task: How many hours until New Year's Day?
```

## What to notice

- **The loop:** call the model, run any tools it asks for, send the results back, repeat until it answers.
- **No eval():** the calculator reads the expression itself and allows only numbers and + - * /.
- **Errors go back as text:** a bad tool call doesn't crash the agent; the model reads the error and can fix its call.
- **MAX_STEPS:** a confused agent can't loop forever.

## Try it yourself

Add a tool of your own: write the function, add it to `TOOLS`, and describe it in `TOOL_SPECS`.
