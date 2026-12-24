# Lesson 5: Use another team's tools with MCP

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **AI Agents From Scratch in Python** on the Build With AI channel.

Ravi's order agent needed live package tracking, and only the shipping team had it. Copying their code into his agent broke as soon as they changed it. With MCP (the Model Context Protocol), the shipping team runs a server, and any agent that speaks MCP can use its tools.

| File | What it is |
|---|---|
| `shipping_server.py` | The shipping team's MCP server, with two tools |
| `agent.py` | Ravi's agent: connects to the server, lists its tools, and calls them |
| `test_mcp.py` | Runs the real server and MCP calls with a pretend model, no Ollama needed |

Written for the official MCP Python SDK 2.x (`pip install mcp`). In 2.x, `FastMCP` is called `MCPServer`.

## Run it

```bash
ollama pull qwen3:4b-instruct
pip install -r requirements.txt
python agent.py         # starts shipping_server.py for you
python test_mcp.py      # no Ollama needed
```

## Try this

Add a `cancel_delivery` tool to `shipping_server.py`. Run the agent again: it shows up in the tool list without changing a line of `agent.py`.
