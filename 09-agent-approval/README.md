# Lesson 6: Make your AI agent ask before it acts (human in the loop)

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **AI Agents From Scratch in Python** on the Build With AI channel.

Ravi's agent got a refund tool, and a customer asked for 50,000 rupees on a 1,200 rupee order. The agent called the tool, and nothing stopped it. This lesson adds a person to the loop.

| File | What it is |
|---|---|
| `agent.py` | The agent with an approval step for risky tools, and a log of every decision |
| `test_approval.py` | Checks it without Ollama, using a pretend model and a pretend person |

## The three rules

1. **Mark the risky tools.** Anything that spends money, sends a message or deletes something goes in `NEEDS_APPROVAL`.
2. **Ask a person, and show the exact call.** The model is told what they decided, so it can tell the customer.
3. **Check inside the tool too, and log every decision.** A refund can never be more than the order's price, even if someone says yes by mistake. Every decision goes into `approvals.log`.

The check sits in the loop, so it works the same for MCP tools from lesson 5.

## Run it

```bash
ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python agent.py
python test_approval.py   # no Ollama needed
```
