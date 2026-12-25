# Learn AI agents and RAG from scratch in Python

**[Watch the free lessons and subscribe on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q?sub_confirmation=1)**

Free, runnable code for the YouTube channel Build With AI: AI agents, RAG, memory, MCP, evals and local models with Ollama, with no LangChain. Every folder goes with one video, and every file runs on its own.

| Folder | Video | Course |
| --- | --- | --- |
| [01-rag-chat-with-pdf](01-rag-chat-with-pdf) | [RAG Project in Python: Chat With Your PDF From Scratch](https://youtu.be/JJf1y1jjTdw) | RAG From Scratch, lesson 1 |
| [02-ai-agent-from-scratch](02-ai-agent-from-scratch) | [How to Build an AI Agent in Python From Scratch](https://youtu.be/AfJwoN-Arlg) | AI Agents From Scratch, lesson 1 |
| [03-local-rag-ollama](03-local-rag-ollama) | [RAG in Python With Ollama](https://youtu.be/SOuxJqt2OjU) | RAG From Scratch, lesson 2 |
| [04-local-ai-agent-ollama](04-local-ai-agent-ollama) | [Build a Local AI Agent in Python With Ollama](https://youtu.be/2x4BbN6DwMQ) | AI Agents From Scratch, lesson 2 |
| [05-ollama-chatbot](05-ollama-chatbot) | [Build an Ollama Chatbot in Python](https://youtu.be/ya5jUU-E5lM) | Special |
| [06-agent-stuck-in-a-loop](06-agent-stuck-in-a-loop) | [Why AI Agents Get Stuck in Loops (and 3 Guards That Fix It)](https://youtu.be/6-aTGmMwGJM) | AI Agents From Scratch, lesson 3 |
| [07-agent-memory](07-agent-memory) | [Give Your AI Agent a Memory That Lasts](https://youtu.be/C4KGfBnMIEE) | AI Agents From Scratch, lesson 4 |
| [08-agent-mcp](08-agent-mcp) | [Connect Any Tool to Your AI Agent With MCP](https://youtu.be/7byZtNqo_wU) | AI Agents From Scratch, lesson 5 |
| [09-agent-approval](09-agent-approval) | [Make Your AI Agent Ask Before It Acts](https://youtu.be/cSUw9HX_z_s) | AI Agents From Scratch, lesson 6 |
| [10-agent-evals](10-agent-evals) | [How Good Is Your AI Agent? Test It With Evals](https://youtu.be/odqerO62X48) | AI Agents From Scratch, lesson 7 |
| [11-complete-order-agent](11-complete-order-agent) | [Build a Complete AI Agent in Python](https://youtu.be/RHjHjzWzXFQ) | AI Agents From Scratch, lesson 8 |
| [12-rag-chunking](12-rag-chunking) | [Your RAG Is Cutting Answers in Half](https://youtu.be/IxvPwftROvs) | RAG From Scratch, lesson 3 |
| [13-rag-hybrid-search](13-rag-hybrid-search) | [Hybrid Search for RAG in Python: BM25 + Embeddings](https://youtu.be/29pK2NimDPM) | RAG From Scratch, lesson 4 |
| [14-rag-reranking](14-rag-reranking) | [Reranking in RAG With Python](https://youtu.be/-sS2r_IdBkw) | RAG From Scratch, lesson 5 |
| [15-rag-grounded-answers](15-rag-grounded-answers) | [Stop RAG Hallucinations in Python: 3 Guards](https://youtu.be/tqtvDgMG14A) | RAG From Scratch, lesson 6 |
| [16-rag-fresh-index](16-rag-fresh-index) | [My RAG Bot Still Said 30 Days: Keep Your Index Fresh](https://youtu.be/FRHjCg-RXac) | RAG From Scratch, lesson 7 |
| [19-rag-project-flask-docs](19-rag-project-flask-docs) | [Build a RAG App That Doesn't Lie: Chat With the Flask Docs (Full Project)](https://youtu.be/S2CfmaxMtOU) | RAG From Scratch, full project |

You need Python 3.10 or newer. Folders 01 and 02 also need an API key from the Claude Console: keep it in an environment variable, never in the code. Folders 03 to 19 run on your own computer with [Ollama](https://ollama.com) and need no key; folder 19 uses Flask's real docs and WordLlama embeddings on CPU. Lessons 3 to 8 of AI Agents From Scratch and lessons 3 on of RAG From Scratch follow Ravi, a junior developer, and each folder has a test file that runs without Ollama.

## Run any lesson

```bash
cd 01-rag-chat-with-pdf        # or any lesson folder
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here   # folders 01 and 02 only
```

Then follow that folder's README. New lessons are added as new numbered folders.
