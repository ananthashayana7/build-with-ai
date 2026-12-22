# Build With AI: code from the videos

Free code for the YouTube channel Build With AI. Every folder is one video, and every file runs on its own.

| Folder | Video | Course |
| --- | --- | --- |
| [01-rag-chat-with-pdf](01-rag-chat-with-pdf) | [RAG Tutorial: Chat With Your PDFs in Python](https://youtu.be/JJf1y1jjTdw) | RAG From Scratch, lesson 1 |
| [02-ai-agent-from-scratch](02-ai-agent-from-scratch) | Build an AI Agent From Scratch in Python | AI Agents From Scratch, lesson 1 |
| [03-local-rag-ollama](03-local-rag-ollama) | RAG in Python With Ollama (coming soon) | RAG From Scratch, lesson 2 |
| [04-local-ai-agent-ollama](04-local-ai-agent-ollama) | Build a Local AI Agent in Python With Ollama (coming soon) | AI Agents From Scratch, lesson 2 |
| [05-ollama-chatbot](05-ollama-chatbot) | Build an Ollama Chatbot in Python (coming soon) | Special |

You need Python 3.10 or newer. Folders 01 and 02 also need an API key from the Claude Console: keep it in an environment variable, never in the code. Folders 03, 04 and 05 run on your own computer with [Ollama](https://ollama.com) and need no key.

## Run any lesson

```bash
cd 01-rag-chat-with-pdf        # or any lesson folder
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here   # folders 01 and 02 only
```

Then follow that folder's README. New lessons are added as new numbered folders.
